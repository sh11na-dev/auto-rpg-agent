/*
 * AutoRPG_R10.c - Native 32-bit x86 HLL Bridge DLL for Rance 10 (AliceSoft System 4.3).
 *
 * Design principles:
 * - Integer-only __cdecl HLL ABI: zero game memory addresses, zero C++ ABI coupling,
 *   zero background VM calls. Safe across all Rance 10 versions/patches.
 * - Supports global troop bonuses, party/enemy buffs, cards/skills, AP/combo resources,
 *   and real-time combat events via atomic `.autorpg_bridge/state.json` & `command.json`.
 * - Compiles both as a real 32-bit Windows PE DLL (`i686-w64-mingw32-gcc`) and as a
 *   native POSIX shared library (`gcc -shared -fPIC`) for automated pytest verification.
 */

#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <direct.h>
#define AUTORPG_EXPORT __declspec(dllexport)
#define AUTORPG_CALL __cdecl
#else
#include <sys/stat.h>
#include <unistd.h>
#define AUTORPG_EXPORT __attribute__((visibility("default")))
#define AUTORPG_CALL
#endif

#define PROTOCOL_VERSION 100
#define MAX_ALLIES 16
#define MAX_ENEMIES 16
#define MAX_BUFFS_PER_ENTITY 16
#define MAX_ACTIONS 64
#define MAX_META 32
#define MAX_EVENTS 24
#define MAX_TEXT_LEN 256
#define MAX_DESC_LEN 512
#define MAX_PATH_BUF 1024

enum {
    CH_ENTITY_NAME = 0,
    CH_ACTION_NAME = 1,
    CH_ACTION_DESC = 2,
    CH_BUFF_NAME = 3,
    CH_META_KEY = 4,
    CH_META_VAL = 5,
    CH_EVENT_LINE = 6,
    CH_INTENT_TEXT = 7,
    CH_BRIDGE_DIR = 8,
    CH_COUNT = 9
};

enum {
    CMD_KIND_NONE = 0,
    CMD_KIND_ACTION = 1,
    CMD_KIND_END_TURN = 2
};

typedef struct {
    char name[MAX_TEXT_LEN];
    int value;
} BuffEntry;

typedef struct {
    int id;
    char name[MAX_TEXT_LEN];
    char intent[MAX_TEXT_LEN];
    int hp;
    int max_hp;
    int shield;
    int buff_count;
    BuffEntry buffs[MAX_BUFFS_PER_ENTITY];
} EntityEntry;

typedef struct {
    int action_id;
    char name[MAX_TEXT_LEN];
    char desc[MAX_DESC_LEN];
    int ap_cost;
    int remaining_uses; /* -1 means unlimited */
    int usable;
    int target_scope; /* 0=none/self/aoe, 1=single_enemy, 2=single_ally */
} ActionEntry;

typedef struct {
    char key[MAX_TEXT_LEN];
    char val_str[MAX_TEXT_LEN];
    int val_int;
    int is_str;
} MetaEntry;

static struct {
    char bridge_dir[MAX_PATH_BUF];
    int enabled;
    int f8_was_down;
    int seq;
    int battle_id;
    int turn;
    int is_boss;
    int ap;
    int max_ap;
    int combo;
    int extra_res;

    int ally_count;
    EntityEntry allies[MAX_ALLIES];

    int enemy_count;
    EntityEntry enemies[MAX_ENEMIES];

    int action_count;
    ActionEntry actions[MAX_ACTIONS];

    int meta_count;
    MetaEntry metas[MAX_META];

    int event_count;
    char events[MAX_EVENTS][MAX_TEXT_LEN];

    char scratch[CH_COUNT][MAX_DESC_LEN];
    int scratch_len[CH_COUNT];

    int cmd_ready;
    int cmd_kind;
    int cmd_action_id;
    int cmd_target_idx;
    int cmd_seq;
    int source_codepage; /* 0=auto (UTF-8 else CP936), 936=GBK, 932=Shift-JIS, 65001=UTF-8 */
} g_state;

static void ensure_initialized(void) {
    if (g_state.bridge_dir[0] == '\0') {
        snprintf(g_state.bridge_dir, sizeof(g_state.bridge_dir), ".autorpg_bridge");
    }
}

static void clear_channel(int ch) {
    if (ch >= 0 && ch < CH_COUNT) {
        g_state.scratch[ch][0] = '\0';
        g_state.scratch_len[ch] = 0;
    }
}

static void ensure_dir_exists(const char *dir_path) {
#ifdef _WIN32
    _mkdir(dir_path);
#else
    mkdir(dir_path, 0755);
#endif
}

static void join_path(char *out, size_t out_sz, const char *dir, const char *name) {
#ifdef _WIN32
    snprintf(out, out_sz, "%s\\%s", dir, name);
#else
    snprintf(out, out_sz, "%s/%s", dir, name);
#endif
}

static int atomic_rename_file(const char *tmp_path, const char *final_path) {
#ifdef _WIN32
    return MoveFileExA(tmp_path, final_path, MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH) ? 1 : 0;
#else
    return rename(tmp_path, final_path) == 0 ? 1 : 0;
#endif
}

static void remove_file_safe(const char *path) {
#ifdef _WIN32
    DeleteFileA(path);
#else
    unlink(path);
#endif
}

/* Strict UTF-8 validation (returns 1 if valid UTF-8, 0 otherwise). */
static int is_valid_utf8(const char *s) {
    const unsigned char *p = (const unsigned char *)s;
    while (*p) {
        unsigned char c = *p;
        if (c < 0x80) {
            p += 1;
        } else if ((c & 0xE0) == 0xC0) {
            if (c < 0xC2 || (p[1] & 0xC0) != 0x80) return 0;
            p += 2;
        } else if ((c & 0xF0) == 0xE0) {
            if ((p[1] & 0xC0) != 0x80 || (p[2] & 0xC0) != 0x80) return 0;
            if (c == 0xE0 && p[1] < 0xA0) return 0;
            if (c == 0xED && p[1] >= 0xA0) return 0;
            p += 3;
        } else if ((c & 0xF8) == 0xF0) {
            if (c > 0xF4 || (p[1] & 0xC0) != 0x80 || (p[2] & 0xC0) != 0x80 || (p[3] & 0xC0) != 0x80) return 0;
            if (c == 0xF0 && p[1] < 0x90) return 0;
            if (c == 0xF4 && p[1] >= 0x90) return 0;
            p += 4;
        } else {
            return 0;
        }
    }
    return 1;
}

static int has_non_ascii(const char *s) {
    const unsigned char *p = (const unsigned char *)s;
    while (*p) {
        if (*p >= 0x80) return 1;
        p++;
    }
    return 0;
}

static void fput_json_utf8_raw(FILE *fp, const char *s) {
    const unsigned char *p;
    fputc('"', fp);
    for (p = (const unsigned char *)s; *p; ++p) {
        unsigned char c = *p;
        if (c == '"') {
            fputs("\\\"", fp);
        } else if (c == '\\') {
            fputs("\\\\", fp);
        } else if (c == '\n') {
            fputs("\\n", fp);
        } else if (c == '\r') {
            fputs("\\r", fp);
        } else if (c == '\t') {
            fputs("\\t", fp);
        } else if (c < 0x20) {
            fprintf(fp, "\\u%04x", (unsigned int)c);
        } else {
            fputc((int)c, fp);
        }
    }
    fputc('"', fp);
}

/* Write a string safely as UTF-8 JSON, transcoding GBK (CP936) / Shift-JIS (CP932) -> UTF-8 on Windows. */
static void fput_json_str(FILE *fp, const char *s) {
#ifdef _WIN32
    if (has_non_ascii(s)) {
        UINT cp = 0;
        if (g_state.source_codepage > 0 && g_state.source_codepage != 65001) {
            cp = (UINT)g_state.source_codepage;
        } else if (g_state.source_codepage == 0 && !is_valid_utf8(s)) {
            cp = 936; /* Default fallback for Chinese Rance 10 (GBK / CP936) */
        }
        if (cp != 0) {
            int wlen = MultiByteToWideChar(cp, 0, s, -1, NULL, 0);
            if (wlen > 0) {
                wchar_t *wbuf = (wchar_t *)malloc((size_t)wlen * sizeof(wchar_t));
                if (wbuf) {
                    if (MultiByteToWideChar(cp, 0, s, -1, wbuf, wlen) > 0) {
                        int u8len = WideCharToMultiByte(CP_UTF8, 0, wbuf, -1, NULL, 0, NULL, NULL);
                        if (u8len > 0) {
                            char *u8buf = (char *)malloc((size_t)u8len);
                            if (u8buf) {
                                if (WideCharToMultiByte(CP_UTF8, 0, wbuf, -1, u8buf, u8len, NULL, NULL) > 0) {
                                    fput_json_utf8_raw(fp, u8buf);
                                    free(u8buf);
                                    free(wbuf);
                                    return;
                                }
                                free(u8buf);
                            }
                        }
                    }
                    free(wbuf);
                }
            }
        }
    }
#endif
    fput_json_utf8_raw(fp, s);
}

/* Simple integer extractor for flat JSON keys like `"seq": 3` or `"action_id": "skill_12"`. */
static int extract_json_int(const char *json, const char *key, int *out_val) {
    char pat[128];
    snprintf(pat, sizeof(pat), "\"%s\"", key);
    const char *pos = strstr(json, pat);
    if (!pos) return 0;
    pos += strlen(pat);
    while (*pos && (*pos == ' ' || *pos == '\t' || *pos == '\r' || *pos == '\n' || *pos == ':')) {
        pos++;
    }
    if (*pos == '"') pos++;
    /* Skip optional prefix such as "skill_", "card_", "enemy_", "ally_" */
    while (*pos && !isdigit((unsigned char)*pos) && *pos != '-' && *pos != '"' && *pos != ',' && *pos != '}') {
        pos++;
    }
    if (*pos == '-' || isdigit((unsigned char)*pos)) {
        *out_val = (int)strtol(pos, NULL, 10);
        return 1;
    }
    return 0;
}

static int extract_json_str(const char *json, const char *key, char *out, size_t out_sz) {
    char pat[128];
    snprintf(pat, sizeof(pat), "\"%s\"", key);
    const char *pos = strstr(json, pat);
    if (!pos) return 0;
    pos += strlen(pat);
    while (*pos && (*pos == ' ' || *pos == '\t' || *pos == '\r' || *pos == '\n' || *pos == ':')) {
        pos++;
    }
    if (*pos != '"') return 0;
    pos++;
    size_t i = 0;
    while (*pos && *pos != '"' && i + 1 < out_sz) {
        if (*pos == '\\' && pos[1]) pos++;
        out[i++] = *pos++;
    }
    out[i] = '\0';
    return 1;
}

/* ==================== Exported HLL API (Integer-Only __cdecl) ==================== */

AUTORPG_EXPORT int AUTORPG_CALL BridgeVersion(void) {
    return PROTOCOL_VERSION;
}

AUTORPG_EXPORT int AUTORPG_CALL SetEnabled(int enabled) {
    g_state.enabled = enabled ? 1 : 0;
    return g_state.enabled;
}

AUTORPG_EXPORT int AUTORPG_CALL IsEnabled(void) {
    ensure_initialized();
#ifdef _WIN32
    /* Edge-triggered F8 toggle inside Rance10.exe without hooking WndProc */
    SHORT key_state = GetAsyncKeyState(VK_F8);
    int is_down = (key_state & 0x8000) ? 1 : 0;
    if (is_down && !g_state.f8_was_down) {
        g_state.enabled = !g_state.enabled;
    }
    g_state.f8_was_down = is_down;
#endif
    return g_state.enabled;
}

AUTORPG_EXPORT int AUTORPG_CALL SetCodePage(int codepage) {
    g_state.source_codepage = codepage;
    return g_state.source_codepage;
}

AUTORPG_EXPORT int AUTORPG_CALL PushTextByte(int channel, int byte_val) {
    if (channel < 0 || channel >= CH_COUNT) return 0;
    if (byte_val <= 0) {
        clear_channel(channel);
        return 1;
    }
    int max_len = (channel == CH_ACTION_DESC) ? (MAX_DESC_LEN - 1) : (MAX_TEXT_LEN - 1);
    if (g_state.scratch_len[channel] < max_len) {
        g_state.scratch[channel][g_state.scratch_len[channel]++] = (char)(byte_val & 0xFF);
        g_state.scratch[channel][g_state.scratch_len[channel]] = '\0';
        return 1;
    }
    return 0;
}

AUTORPG_EXPORT int AUTORPG_CALL CommitBridgeDir(void) {
    if (g_state.scratch_len[CH_BRIDGE_DIR] > 0) {
        snprintf(g_state.bridge_dir, sizeof(g_state.bridge_dir), "%s", g_state.scratch[CH_BRIDGE_DIR]);
        clear_channel(CH_BRIDGE_DIR);
        return 1;
    }
    return 0;
}

AUTORPG_EXPORT int AUTORPG_CALL BeginState(int battle_id, int turn, int is_boss) {
    ensure_initialized();
    g_state.seq += 1;
    g_state.battle_id = battle_id;
    g_state.turn = turn > 0 ? turn : 1;
    g_state.is_boss = is_boss ? 1 : 0;
    g_state.ap = 0;
    g_state.max_ap = 0;
    g_state.combo = 0;
    g_state.extra_res = 0;
    g_state.ally_count = 0;
    g_state.enemy_count = 0;
    g_state.action_count = 0;
    g_state.meta_count = 0;
    g_state.event_count = 0;
    g_state.cmd_ready = 0;
    g_state.cmd_kind = CMD_KIND_NONE;
    g_state.cmd_action_id = -1;
    g_state.cmd_target_idx = -1;
    for (int i = 0; i < CH_BRIDGE_DIR; ++i) {
        clear_channel(i);
    }
    return g_state.seq;
}

AUTORPG_EXPORT int AUTORPG_CALL SetResources(int ap, int max_ap, int combo, int extra_res) {
    g_state.ap = ap;
    g_state.max_ap = max_ap;
    g_state.combo = combo;
    g_state.extra_res = extra_res;
    return 1;
}

AUTORPG_EXPORT int AUTORPG_CALL AddAlly(int ally_id, int hp, int max_hp, int shield) {
    if (g_state.ally_count >= MAX_ALLIES) return -1;
    int idx = g_state.ally_count++;
    EntityEntry *e = &g_state.allies[idx];
    e->id = ally_id;
    e->hp = hp;
    e->max_hp = max_hp > 0 ? max_hp : 1;
    e->shield = shield > 0 ? shield : 0;
    e->buff_count = 0;
    if (g_state.scratch_len[CH_ENTITY_NAME] > 0) {
        snprintf(e->name, sizeof(e->name), "%s", g_state.scratch[CH_ENTITY_NAME]);
    } else {
        snprintf(e->name, sizeof(e->name), "Ally_%d", ally_id);
    }
    if (g_state.scratch_len[CH_INTENT_TEXT] > 0) {
        snprintf(e->intent, sizeof(e->intent), "%s", g_state.scratch[CH_INTENT_TEXT]);
    } else {
        e->intent[0] = '\0';
    }
    clear_channel(CH_ENTITY_NAME);
    clear_channel(CH_INTENT_TEXT);
    return idx;
}

AUTORPG_EXPORT int AUTORPG_CALL AddEnemy(int enemy_id, int hp, int max_hp, int shield) {
    if (g_state.enemy_count >= MAX_ENEMIES) return -1;
    int idx = g_state.enemy_count++;
    EntityEntry *e = &g_state.enemies[idx];
    e->id = enemy_id;
    e->hp = hp;
    e->max_hp = max_hp > 0 ? max_hp : 1;
    e->shield = shield > 0 ? shield : 0;
    e->buff_count = 0;
    if (g_state.scratch_len[CH_ENTITY_NAME] > 0) {
        snprintf(e->name, sizeof(e->name), "%s", g_state.scratch[CH_ENTITY_NAME]);
    } else {
        snprintf(e->name, sizeof(e->name), "Enemy_%d", enemy_id);
    }
    if (g_state.scratch_len[CH_INTENT_TEXT] > 0) {
        snprintf(e->intent, sizeof(e->intent), "%s", g_state.scratch[CH_INTENT_TEXT]);
    } else {
        e->intent[0] = '\0';
    }
    clear_channel(CH_ENTITY_NAME);
    clear_channel(CH_INTENT_TEXT);
    return idx;
}

AUTORPG_EXPORT int AUTORPG_CALL AddBuff(int side, int entity_idx, int value_or_turns) {
    EntityEntry *e = NULL;
    if (side == 0 && entity_idx >= 0 && entity_idx < g_state.ally_count) {
        e = &g_state.allies[entity_idx];
    } else if (side == 1 && entity_idx >= 0 && entity_idx < g_state.enemy_count) {
        e = &g_state.enemies[entity_idx];
    }
    if (!e || e->buff_count >= MAX_BUFFS_PER_ENTITY) {
        clear_channel(CH_BUFF_NAME);
        return 0;
    }
    BuffEntry *b = &e->buffs[e->buff_count++];
    if (g_state.scratch_len[CH_BUFF_NAME] > 0) {
        snprintf(b->name, sizeof(b->name), "%s", g_state.scratch[CH_BUFF_NAME]);
    } else {
        snprintf(b->name, sizeof(b->name), "Buff_%d", e->buff_count);
    }
    b->value = value_or_turns;
    clear_channel(CH_BUFF_NAME);
    return 1;
}

AUTORPG_EXPORT int AUTORPG_CALL AddAction(
    int action_id,
    int ap_cost,
    int remaining_uses,
    int usable,
    int target_scope
) {
    if (g_state.action_count >= MAX_ACTIONS) return -1;
    int idx = g_state.action_count++;
    ActionEntry *a = &g_state.actions[idx];
    a->action_id = action_id;
    a->ap_cost = ap_cost;
    a->remaining_uses = remaining_uses;
    a->usable = usable ? 1 : 0;
    a->target_scope = target_scope;
    if (g_state.scratch_len[CH_ACTION_NAME] > 0) {
        snprintf(a->name, sizeof(a->name), "%s", g_state.scratch[CH_ACTION_NAME]);
    } else {
        snprintf(a->name, sizeof(a->name), "Skill_%d", action_id);
    }
    if (g_state.scratch_len[CH_ACTION_DESC] > 0) {
        snprintf(a->desc, sizeof(a->desc), "%s", g_state.scratch[CH_ACTION_DESC]);
    } else {
        a->desc[0] = '\0';
    }
    clear_channel(CH_ACTION_NAME);
    clear_channel(CH_ACTION_DESC);
    return idx;
}

/* Global troop level bonuses, leadership buffs, difficulty rank, party passives, etc. */
AUTORPG_EXPORT int AUTORPG_CALL AddMetaInt(int value) {
    if (g_state.meta_count >= MAX_META) {
        clear_channel(CH_META_KEY);
        return 0;
    }
    MetaEntry *m = &g_state.metas[g_state.meta_count++];
    if (g_state.scratch_len[CH_META_KEY] > 0) {
        snprintf(m->key, sizeof(m->key), "%s", g_state.scratch[CH_META_KEY]);
    } else {
        snprintf(m->key, sizeof(m->key), "meta_%d", g_state.meta_count);
    }
    m->val_int = value;
    m->val_str[0] = '\0';
    m->is_str = 0;
    clear_channel(CH_META_KEY);
    return 1;
}

AUTORPG_EXPORT int AUTORPG_CALL AddMetaText(void) {
    if (g_state.meta_count >= MAX_META) {
        clear_channel(CH_META_KEY);
        clear_channel(CH_META_VAL);
        return 0;
    }
    MetaEntry *m = &g_state.metas[g_state.meta_count++];
    if (g_state.scratch_len[CH_META_KEY] > 0) {
        snprintf(m->key, sizeof(m->key), "%s", g_state.scratch[CH_META_KEY]);
    } else {
        snprintf(m->key, sizeof(m->key), "meta_%d", g_state.meta_count);
    }
    snprintf(m->val_str, sizeof(m->val_str), "%s", g_state.scratch[CH_META_VAL]);
    m->val_int = 0;
    m->is_str = 1;
    clear_channel(CH_META_KEY);
    clear_channel(CH_META_VAL);
    return 1;
}

AUTORPG_EXPORT int AUTORPG_CALL AddEvent(void) {
    if (g_state.event_count < MAX_EVENTS && g_state.scratch_len[CH_EVENT_LINE] > 0) {
        snprintf(g_state.events[g_state.event_count++], MAX_TEXT_LEN, "%s", g_state.scratch[CH_EVENT_LINE]);
    }
    clear_channel(CH_EVENT_LINE);
    return g_state.event_count;
}

static void write_entity_json(FILE *fp, const EntityEntry *e, const char *side, int idx) {
    fprintf(fp, "{\"id\":\"%s_%d\",\"name\":", side, idx);
    fput_json_str(fp, e->name);
    fprintf(fp, ",\"side\":\"%s\",\"hp\":%d,\"max_hp\":%d,\"shield\":%d,\"buffs\":[",
            side, e->hp, e->max_hp, e->shield);
    for (int b = 0; b < e->buff_count; ++b) {
        if (b > 0) fputc(',', fp);
        char buf[MAX_TEXT_LEN + 32];
        if (e->buffs[b].value > 0) {
            snprintf(buf, sizeof(buf), "%s(%d)", e->buffs[b].name, e->buffs[b].value);
            fput_json_str(fp, buf);
        } else {
            fput_json_str(fp, e->buffs[b].name);
        }
    }
    fputs("],\"intent\":", fp);
    if (e->intent[0]) {
        fput_json_str(fp, e->intent);
    } else {
        fputs("null", fp);
    }
    fprintf(fp, ",\"extra\":{\"raw_id\":%d}}", e->id);
}

AUTORPG_EXPORT int AUTORPG_CALL CommitState(void) {
    ensure_initialized();
    ensure_dir_exists(g_state.bridge_dir);

    char cmd_path[MAX_PATH_BUF], tmp_path[MAX_PATH_BUF], state_path[MAX_PATH_BUF];
    join_path(cmd_path, sizeof(cmd_path), g_state.bridge_dir, "command.json");
    join_path(tmp_path, sizeof(tmp_path), g_state.bridge_dir, "state.tmp");
    join_path(state_path, sizeof(state_path), g_state.bridge_dir, "state.json");
    remove_file_safe(cmd_path);

    FILE *fp = fopen(tmp_path, "wb");
    if (!fp) return 0;

    fprintf(fp, "{\n  \"seq\": %d,\n  \"awaiting_input\": true,\n  \"engine\": \"rance10_hll\",\n", g_state.seq);
    fputs("  \"game_rules\": \"当前游戏为《兰斯10》（Rance 10）回合制卡牌战斗。注意 AP 消耗与积攒、0费连击技能衔接、敌方护盾/抗性/异常状态与全局部队加成；AP 不足或无高收益动作时可选择结束回合。\",\n", fp);
    fputs("  \"state\": {\n", fp);
    fprintf(fp, "    \"battle_id\": \"r10_battle_%d\",\n", g_state.battle_id);
    fprintf(fp, "    \"turn\": %d,\n", g_state.turn);
    fprintf(fp, "    \"is_boss_battle\": %s,\n", g_state.is_boss ? "true" : "false");
    fprintf(fp, "    \"resources\": {\"AP\": %d, \"max_AP\": %d, \"combo\": %d",
            g_state.ap, g_state.max_ap, g_state.combo);
    if (g_state.extra_res != 0) {
        fprintf(fp, ", \"extra\": %d", g_state.extra_res);
    }
    fputs("},\n    \"allies\": [", fp);
    for (int i = 0; i < g_state.ally_count; ++i) {
        if (i > 0) fputc(',', fp);
        write_entity_json(fp, &g_state.allies[i], "ally", i);
    }
    fputs("],\n    \"enemies\": [", fp);
    for (int i = 0; i < g_state.enemy_count; ++i) {
        if (i > 0) fputc(',', fp);
        write_entity_json(fp, &g_state.enemies[i], "enemy", i);
    }
    fputs("],\n    \"available_actions\": [", fp);
    for (int i = 0; i < g_state.action_count; ++i) {
        const ActionEntry *a = &g_state.actions[i];
        if (i > 0) fputc(',', fp);
        fprintf(fp, "{\"action_id\":\"skill_%d\",\"name\":", a->action_id);
        fput_json_str(fp, a->name);
        fprintf(fp, ",\"category\":\"%s\",\"cost\":{\"AP\":%d},",
                a->action_id < 0 ? "end_turn" : "attack", a->ap_cost);
        if (a->remaining_uses >= 0) {
            fprintf(fp, "\"remaining_uses\":%d,", a->remaining_uses);
        } else {
            fputs("\"remaining_uses\":null,", fp);
        }
        fprintf(fp, "\"usable\":%s,\"description\":", a->usable ? "true" : "false");
        fput_json_str(fp, a->desc);
        fputs(",\"valid_targets\":[", fp);
        int t_written = 0;
        if (a->target_scope == 1) {
            for (int e = 0; e < g_state.enemy_count; ++e) {
                if (g_state.enemies[e].hp > 0) {
                    if (t_written++ > 0) fputc(',', fp);
                    fprintf(fp, "\"enemy_%d\"", e);
                }
            }
        } else if (a->target_scope == 2) {
            for (int al = 0; al < g_state.ally_count; ++al) {
                if (g_state.allies[al].hp > 0) {
                    if (t_written++ > 0) fputc(',', fp);
                    fprintf(fp, "\"ally_%d\"", al);
                }
            }
        }
        fprintf(fp, "],\"extra\":{\"raw_action_id\":%d}}", a->action_id);
    }
    /* Always expose end_turn if the caller did not register one explicitly */
    int has_end_turn = 0;
    for (int i = 0; i < g_state.action_count; ++i) {
        if (g_state.actions[i].action_id < 0) has_end_turn = 1;
    }
    if (!has_end_turn) {
        if (g_state.action_count > 0) fputc(',', fp);
        fputs("{\"action_id\":\"end_turn\",\"name\":\"结束回合\",\"category\":\"end_turn\",\"cost\":{},\"remaining_uses\":null,\"usable\":true,\"description\":\"结束我方回合并进入敌方行动。\",\"valid_targets\":[]}", fp);
    }

    fputs("],\n    \"recent_events\": [", fp);
    for (int i = 0; i < g_state.event_count; ++i) {
        if (i > 0) fputc(',', fp);
        fput_json_str(fp, g_state.events[i]);
    }
    fputs("],\n    \"extra_context\": ", fp);

    /* Pack global troop level bonuses / leadership buffs / metadata cleanly into extra_context */
    char extra_buf[2048];
    extra_buf[0] = '\0';
    size_t pos = 0;
    for (int i = 0; i < g_state.meta_count && pos + 64 < sizeof(extra_buf); ++i) {
        const MetaEntry *m = &g_state.metas[i];
        int n = 0;
        if (m->is_str) {
            n = snprintf(extra_buf + pos, sizeof(extra_buf) - pos, "%s%s=%s",
                         i > 0 ? "; " : "全局部队/战场加成: ", m->key, m->val_str);
        } else {
            n = snprintf(extra_buf + pos, sizeof(extra_buf) - pos, "%s%s=%d",
                         i > 0 ? "; " : "全局部队/战场加成: ", m->key, m->val_int);
        }
        if (n > 0) pos += (size_t)n;
    }
    fput_json_str(fp, extra_buf);
    fputs("\n  }\n}\n", fp);
    fclose(fp);

    return atomic_rename_file(tmp_path, state_path) ? g_state.seq : 0;
}

AUTORPG_EXPORT int AUTORPG_CALL WriteIdle(void) {
    ensure_initialized();
    ensure_dir_exists(g_state.bridge_dir);
    char tmp_path[MAX_PATH_BUF], state_path[MAX_PATH_BUF];
    join_path(tmp_path, sizeof(tmp_path), g_state.bridge_dir, "state.tmp");
    join_path(state_path, sizeof(state_path), g_state.bridge_dir, "state.json");
    FILE *fp = fopen(tmp_path, "wb");
    if (!fp) return 0;
    fprintf(fp, "{\"seq\":%d,\"awaiting_input\":false,\"engine\":\"rance10_hll\"}\n", g_state.seq);
    fclose(fp);
    return atomic_rename_file(tmp_path, state_path);
}

AUTORPG_EXPORT int AUTORPG_CALL PollCommand(void) {
    ensure_initialized();
    char cmd_path[MAX_PATH_BUF];
    join_path(cmd_path, sizeof(cmd_path), g_state.bridge_dir, "command.json");
    FILE *fp = fopen(cmd_path, "rb");
    if (!fp) return 0;

    char buf[4096];
    size_t n = fread(buf, 1, sizeof(buf) - 1, fp);
    fclose(fp);
    buf[n] = '\0';
    if (n == 0) return 0;

    int parsed_seq = -1;
    if (extract_json_int(buf, "seq", &parsed_seq) && parsed_seq != g_state.seq) {
        return 0;
    }

    char action_str[128] = {0};
    if (!extract_json_str(buf, "action_id", action_str, sizeof(action_str))) {
        return 0;
    }

    if (strcmp(action_str, "end_turn") == 0) {
        g_state.cmd_kind = CMD_KIND_END_TURN;
        g_state.cmd_action_id = -1;
    } else {
        int act_num = -1;
        if (!extract_json_int(buf, "action_id", &act_num)) {
            return 0;
        }
        g_state.cmd_kind = CMD_KIND_ACTION;
        g_state.cmd_action_id = act_num;
    }

    int target_idx = -1;
    extract_json_int(buf, "target_id", &target_idx);
    g_state.cmd_target_idx = target_idx;
    g_state.cmd_seq = g_state.seq;
    g_state.cmd_ready = 1;
    return 1;
}

AUTORPG_EXPORT int AUTORPG_CALL GetCommandKind(void) {
    return g_state.cmd_ready ? g_state.cmd_kind : CMD_KIND_NONE;
}

AUTORPG_EXPORT int AUTORPG_CALL GetCommandAction(void) {
    return g_state.cmd_ready ? g_state.cmd_action_id : -1;
}

AUTORPG_EXPORT int AUTORPG_CALL GetCommandTarget(void) {
    return g_state.cmd_ready ? g_state.cmd_target_idx : -1;
}

AUTORPG_EXPORT int AUTORPG_CALL AckCommand(void) {
    ensure_initialized();
    char cmd_path[MAX_PATH_BUF];
    join_path(cmd_path, sizeof(cmd_path), g_state.bridge_dir, "command.json");
    remove_file_safe(cmd_path);
    g_state.cmd_ready = 0;
    g_state.cmd_kind = CMD_KIND_NONE;
    g_state.cmd_action_id = -1;
    g_state.cmd_target_idx = -1;
    WriteIdle();
    return 1;
}
