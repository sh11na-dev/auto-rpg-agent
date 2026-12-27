/*:
 * @target MZ
 * @plugindesc [AutoRPG-Agent] Universal AI Auto-Battle Bridge for RPG Maker MV & MZ
 * @author AutoRPG-Agent
 *
 * @param bridgeDir
 * @text Bridge Directory
 * @desc Relative (to game root) or absolute directory for state.json / command.json exchange.
 * @default .autorpg_bridge
 *
 * @param enabledByDefault
 * @text Enabled By Default
 * @desc Whether AI takeover starts enabled on boot (can be toggled anytime with the hotkey).
 * @type boolean
 * @default false
 *
 * @param toggleKey
 * @text In-Game Toggle Key
 * @desc Keyboard key (event.key, e.g. F8 or F9) to toggle AI battle takeover inside the game.
 * @default F8
 *
 * @param pollFrames
 * @text Command Poll Interval (frames)
 * @desc How many frames between checking command.json while waiting for AI decision (60fps -> 6 = 100ms).
 * @type number
 * @min 1
 * @max 60
 * @default 6
 *
 * @param includeItems
 * @text Include Battle Items
 * @desc Expose usable consumable items from the party inventory to the AI.
 * @type boolean
 * @default true
 *
 * @param httpBridgeUrl
 * @text HTTP Bridge Base URL (Browser fallback)
 * @desc Used automatically when running inside a web browser without Node.js fs (default: /_autorpg).
 * @default /_autorpg
 *
 * @help
 * AutoRPG_Bridge.js connects any standard turn-based RPG Maker MV or MZ game
 * to AutoRPG-Agent (both BYOK API mode and MCP Agent-window mode).
 *
 * Supports both NW.js desktop exports (local filesystem bridge) and web/browser
 * builds (automatic HTTP fetch bridge fallback).
 *
 * How it works:
 * 1. Captures native Window_BattleLog lines in real time (zero OCR/memory hacks).
 * 2. When awaiting player battle input (and AI takeover is ON), publishes an atomic
 *    `state.json` snapshot containing exact HP/MP/TP, buffs, enemies, and every
 *    legal skill/item with the game's original localized descriptions.
 * 3. Polls `command.json` written by AutoRPG-Agent and dispatches the chosen
 *    skill/item/target directly through BattleManager (works at any resolution).
 * 4. Press F8 (configurable) at any time to toggle AI takeover ON/OFF.
 */

(function () {
    "use strict";

    var PLUGIN_NAME = "AutoRPG_Bridge";
    var params =
        typeof PluginManager !== "undefined" && PluginManager.parameters
            ? PluginManager.parameters(PLUGIN_NAME) || {}
            : {};

    var BRIDGE_DIR_PARAM = String(params.bridgeDir || ".autorpg_bridge");
    var ENABLED_BY_DEFAULT = String(params.enabledByDefault || "false").toLowerCase() === "true";
    var TOGGLE_KEY = String(params.toggleKey || "F8").toLowerCase();
    var POLL_FRAMES = Math.max(1, parseInt(params.pollFrames || "6", 10) || 6);
    var INCLUDE_ITEMS = String(params.includeItems || "true").toLowerCase() !== "false";
    var HTTP_BRIDGE_URL = String(params.httpBridgeUrl || "/_autorpg").replace(/\/+$/, "");
    var AUTO_ADVANCE_MESSAGES = String(params.autoAdvanceMessages || "true").toLowerCase() !== "false";

    var isNwjs =
        ((typeof Utils !== "undefined" && typeof Utils.isNwjs === "function" && Utils.isNwjs()) ||
            (typeof process !== "undefined" && process.versions && process.versions.node)) &&
        typeof require === "function";

    var useHttpBridge = !isNwjs && typeof fetch === "function";

    if (!isNwjs && !useHttpBridge) {
        console.warn("[AutoRPG_Bridge] Neither Node/NW.js fs nor browser fetch is available; bridge inactive.");
        return;
    }

    var fs = isNwjs ? require("fs") : null;
    var path = isNwjs ? require("path") : null;

    function resolveBridgeDir() {
        if (!isNwjs) return HTTP_BRIDGE_URL;
        if (path.isAbsolute(BRIDGE_DIR_PARAM)) {
            return BRIDGE_DIR_PARAM;
        }
        var baseDir = process.cwd();
        try {
            if (typeof StorageManager !== "undefined" && typeof StorageManager.fileDirectoryPath === "function") {
                var mzSavePath = String(StorageManager.fileDirectoryPath() || "").replace(/[\\/]+$/, "");
                if (mzSavePath) {
                    baseDir = path.dirname(mzSavePath);
                }
            } else if (
                typeof StorageManager !== "undefined" &&
                typeof StorageManager.localFileDirectoryPath === "function"
            ) {
                var mvSavePath = String(StorageManager.localFileDirectoryPath() || "").replace(/[\\/]+$/, "");
                if (mvSavePath) {
                    baseDir = path.dirname(mvSavePath);
                }
            } else if (
                typeof window !== "undefined" &&
                window.location &&
                window.location.protocol === "file:" &&
                window.location.pathname
            ) {
                var locPath = decodeURIComponent(window.location.pathname);
                if (process.platform === "win32" && locPath.startsWith("/")) {
                    locPath = locPath.slice(1);
                }
                baseDir = path.dirname(locPath);
            }
        } catch (_err) {
            baseDir = process.cwd();
        }
        return path.resolve(baseDir, BRIDGE_DIR_PARAM);
    }

    var BRIDGE_DIR = resolveBridgeDir();
    var STATE_PATH = isNwjs ? path.join(BRIDGE_DIR, "state.json") : HTTP_BRIDGE_URL + "/state";
    var STATE_TMP_PATH = isNwjs ? path.join(BRIDGE_DIR, "state.tmp") : "";
    var COMMAND_PATH = isNwjs ? path.join(BRIDGE_DIR, "command.json") : HTTP_BRIDGE_URL + "/command";
    var WORLD_CONFIG_PATH = isNwjs ? path.join(BRIDGE_DIR, "world_config.json") : "";
    var WORLD_STATE_PATH = isNwjs ? path.join(BRIDGE_DIR, "world_state.json") : "";
    var WORLD_STATE_TMP_PATH = isNwjs ? path.join(BRIDGE_DIR, "world_state.tmp") : "";
    var WORLD_COMMAND_PATH = isNwjs ? path.join(BRIDGE_DIR, "world_command.json") : "";
    var httpPollInFlight = false;
    var pendingHttpCommand = null;

    function ensureBridgeDir() {
        if (isNwjs && !fs.existsSync(BRIDGE_DIR)) {
            fs.mkdirSync(BRIDGE_DIR, { recursive: true });
        }
    }

    function writeJsonAtomic(targetPath, tmpPath, obj) {
        if (isNwjs) {
            ensureBridgeDir();
            var data = JSON.stringify(obj, null, 2);
            fs.writeFileSync(tmpPath, data, "utf8");
            try {
                fs.renameSync(tmpPath, targetPath);
            } catch (err) {
                if (err && (err.code === "EPERM" || err.code === "EBUSY")) {
                    fs.writeFileSync(targetPath, data, "utf8");
                    try { fs.unlinkSync(tmpPath); } catch (_) {}
                } else {
                    throw err;
                }
            }
        } else if (useHttpBridge) {
            fetch(STATE_PATH, {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify(obj)
            }).catch(function () {
                // Ignore transient network errors when agent server is offline
            });
        }
    }

    function safeUnlink(filePath, seq) {
        if (isNwjs) {
            try {
                if (fs.existsSync(filePath)) {
                    fs.unlinkSync(filePath);
                }
            } catch (_err) {
                // Ignore transient lock errors
            }
        } else if (useHttpBridge && filePath === COMMAND_PATH) {
            pendingHttpCommand = null;
            var url = seq !== undefined && seq !== null
                ? COMMAND_PATH + "?seq=" + encodeURIComponent(String(seq))
                : COMMAND_PATH;
            fetch(url, { method: "DELETE" }).catch(function () {});
        }
    }

    // Strip RPG Maker control codes (\C[n], \I[n], \V[n], etc.) for clean LLM text
    function cleanText(raw) {
        if (!raw) return "";
        return String(raw)
            .replace(/\\[A-Za-z]+\[\d+\]/g, "")
            .replace(/\\[.\|^!><{}\$]/g, "")
            .replace(/\r?\n/g, " ")
            .replace(/\s+/g, " ")
            .trim();
    }

    var PARAM_LABELS = ["MHP", "MMP", "ATK", "DEF", "MAT", "MDF", "AGI", "LUK"];

    function collectBuffs(battler) {
        var buffs = [];
        try {
            var states = typeof battler.states === "function" ? battler.states() : [];
            for (var i = 0; i < states.length; i++) {
                var st = states[i];
                if (!st || !st.name) continue;
                var turns = battler._stateTurns && battler._stateTurns[st.id];
                if (typeof turns === "number" && turns > 0 && st.autoRemovalTiming > 0) {
                    buffs.push(st.name + "(" + turns + "T)");
                } else {
                    buffs.push(st.name);
                }
            }
            if (Array.isArray(battler._buffs)) {
                for (var p = 0; p < battler._buffs.length; p++) {
                    var lvl = battler._buffs[p];
                    if (lvl && lvl !== 0) {
                        var sign = lvl > 0 ? "+" : "";
                        buffs.push(PARAM_LABELS[p] + sign + lvl);
                    }
                }
            }
        } catch (_err) {
            // Ignore non-standard battler extensions
        }
        return buffs;
    }

    function scopeLabel(scope) {
        var labels = {
            1: "[单体敌方]",
            2: "[全体敌方]",
            3: "[随机1敌]",
            4: "[随机2敌]",
            5: "[随机3敌]",
            6: "[随机4敌]",
            7: "[单体友方]",
            8: "[全体友方]",
            9: "[单体阵亡友方]",
            10: "[全体阵亡友方]",
            11: "[自身]",
            12: "[单体友方(含阵亡)]",
            13: "[全体友方(含阵亡)]",
            14: "[敌我全体]"
        };
        return labels[scope] || "";
    }

    function validTargetsForScope(scope, allies, enemies) {
        var targets = [];
        var i;
        if (scope === 1) {
            for (i = 0; i < enemies.length; i++) {
                if (enemies[i].hp > 0) targets.push(enemies[i].id);
            }
        } else if (scope === 7) {
            for (i = 0; i < allies.length; i++) {
                if (allies[i].hp > 0) targets.push(allies[i].id);
            }
        } else if (scope === 9) {
            for (i = 0; i < allies.length; i++) {
                if (allies[i].hp <= 0) targets.push(allies[i].id);
            }
        } else if (scope === 12) {
            for (i = 0; i < allies.length; i++) {
                targets.push(allies[i].id);
            }
        }
        return targets;
    }

    function inferCategory(itemObj, isGuard) {
        if (isGuard) return "support";
        var dmgType = itemObj && itemObj.damage ? itemObj.damage.type : 0;
        var hitType = itemObj ? itemObj.hitType : 0;
        var scope = itemObj ? itemObj.scope : 0;
        if (dmgType === 3 || dmgType === 4) return "heal";
        if (dmgType === 1 || dmgType === 2 || dmgType === 5 || dmgType === 6) {
            return hitType === 2 ? "magic" : "attack";
        }
        if (scope >= 7 && scope <= 13) return "support";
        if (scope >= 1 && scope <= 6) return "debuff";
        return "other";
    }

    function isBossBattle(allies, enemies) {
        try {
            if (typeof BattleManager !== "undefined" && BattleManager._canEscape === false) {
                return true;
            }
            if (typeof $gameTroop !== "undefined" && typeof $gameTroop.troop === "function") {
                var troop = $gameTroop.troop();
                if (troop && /boss|魔王|魔人|头目|首领/i.test(troop.name || "")) {
                    return true;
                }
            }
        } catch (_err) {
            // Fall through to HP heuristic
        }
        var totalAllyMhp = 0;
        for (var i = 0; i < allies.length; i++) totalAllyMhp += allies[i].max_hp || 0;
        var avgAllyMhp = allies.length > 0 ? totalAllyMhp / allies.length : 100;
        for (var j = 0; j < enemies.length; j++) {
            if (enemies[j].max_hp >= avgAllyMhp * 2.5) {
                return true;
            }
        }
        return false;
    }

    // Shared runtime bridge state
    var bridge = {
        enabled: ENABLED_BY_DEFAULT,
        battleCounter: 0,
        battleId: "rm_battle_0",
        seq: 0,
        waitingSeq: null,
        frameCount: 0,
        recentEvents: [],
        bannerSprite: null
    };

    function pushBattleEvent(text) {
        var clean = cleanText(text);
        if (!clean) return;
        bridge.recentEvents.push(clean);
        if (bridge.recentEvents.length > 20) {
            bridge.recentEvents = bridge.recentEvents.slice(-20);
        }
    }

    function buildBattleEnvelope(activeActor) {
        var partyMembers = $gameParty.battleMembers();
        var troopMembers = $gameTroop.members();

        var isTpbMode =
            typeof BattleManager !== "undefined" &&
            typeof BattleManager.isTpb === "function" &&
            !!BattleManager.isTpb();

        function readTpbInfo(battler) {
            if (!isTpbMode || !battler) return null;
            var pct = Math.max(0, Math.min(100, Math.round((Number(battler._tpbChargeTime) || 0) * 100)));
            var st = String(battler._tpbState || "");
            return { tpb_pct: pct, tpb_state: st };
        }

        var allies = [];
        var activeActorIndex = -1;
        for (var i = 0; i < partyMembers.length; i++) {
            var a = partyMembers[i];
            var isActive = a === activeActor;
            if (isActive) activeActorIndex = i;
            var allyExtra = {
                mp: a.mp,
                max_mp: a.mmp,
                tp: typeof a.tp === "number" ? a.tp : 0,
                max_tp: typeof a.maxTp === "function" ? a.maxTp() : 100,
                is_active: isActive,
                party_index: i
            };
            var allyTpb = readTpbInfo(a);
            if (allyTpb) {
                allyExtra.tpb_pct = allyTpb.tpb_pct;
                allyExtra.tpb_state = allyTpb.tpb_state;
            }
            allies.push({
                id: "ally_" + i,
                name: a.name(),
                side: "ally",
                hp: a.hp,
                max_hp: a.mhp,
                shield: 0,
                buffs: collectBuffs(a),
                intent: isActive ? "当前行动角色" : null,
                extra: allyExtra
            });
        }

        var enemies = [];
        for (var j = 0; j < troopMembers.length; j++) {
            var e = troopMembers[j];
            if (typeof e.isAppeared === "function" && !e.isAppeared()) {
                continue;
            }
            var enemyExtra = {
                mp: e.mp,
                max_mp: e.mmp,
                troop_index: j
            };
            var enemyIntent = null;
            var enemyTpb = e.isAlive() ? readTpbInfo(e) : null;
            if (enemyTpb) {
                enemyExtra.tpb_pct = enemyTpb.tpb_pct;
                enemyExtra.tpb_state = enemyTpb.tpb_state;
                enemyIntent = enemyTpb.tpb_state
                    ? ("TPB " + enemyTpb.tpb_pct + "% (" + enemyTpb.tpb_state + ")")
                    : ("TPB " + enemyTpb.tpb_pct + "%");
            }
            enemies.push({
                id: "enemy_" + j,
                name: e.name(),
                side: "enemy",
                hp: e.isAlive() ? e.hp : 0,
                max_hp: e.mhp,
                shield: 0,
                buffs: e.isAlive() ? collectBuffs(e) : ["阵亡"],
                intent: enemyIntent,
                extra: enemyExtra
            });
        }

        var actions = [];
        var seenSkillIds = {};

        function addSkillAction(skill, isGuard) {
            if (!skill || seenSkillIds[skill.id]) return;
            seenSkillIds[skill.id] = true;

            var validTargets = validTargetsForScope(skill.scope, allies, enemies);
            var needsSingleTarget = skill.scope === 1 || skill.scope === 7 || skill.scope === 9 || skill.scope === 12;
            var usable = typeof activeActor.canUse === "function" ? !!activeActor.canUse(skill) : true;
            if (needsSingleTarget && validTargets.length === 0) {
                usable = false;
            }

            var cost = {};
            var mpCost = typeof activeActor.skillMpCost === "function" ? activeActor.skillMpCost(skill) : (skill.mpCost || 0);
            var tpCost = typeof activeActor.skillTpCost === "function" ? activeActor.skillTpCost(skill) : (skill.tpCost || 0);
            if (mpCost > 0) cost.MP = mpCost;
            if (tpCost > 0) cost.TP = tpCost;

            var desc = cleanText(skill.description);
            var sLabel = scopeLabel(skill.scope);
            var fullDesc = sLabel ? (sLabel + (desc ? " " + desc : "")) : desc;

            actions.push({
                action_id: "skill_" + skill.id,
                name: skill.name,
                category: inferCategory(skill, isGuard),
                cost: cost,
                remaining_uses: null,
                usable: usable,
                description: fullDesc,
                valid_targets: validTargets,
                extra: { skill_id: skill.id, scope: skill.scope, is_guard: !!isGuard }
            });
        }

        // 1. Standard Attack & Guard
        if (typeof $dataSkills !== "undefined") {
            var attackId = typeof activeActor.attackSkillId === "function" ? activeActor.attackSkillId() : 1;
            var guardId = typeof activeActor.guardSkillId === "function" ? activeActor.guardSkillId() : 2;
            if ($dataSkills[attackId]) addSkillAction($dataSkills[attackId], false);
            if ($dataSkills[guardId]) addSkillAction($dataSkills[guardId], true);
        }

        // 2. Actor's learned/available skills filtered by allowed skill types
        var allowedSkillTypes = null;
        if (typeof activeActor.skillTypes === "function") {
            allowedSkillTypes = activeActor.skillTypes();
        } else if (typeof activeActor.addedSkillTypes === "function") {
            allowedSkillTypes = activeActor.addedSkillTypes();
        }

        var skills = typeof activeActor.skills === "function" ? activeActor.skills() : [];
        for (var sIdx = 0; sIdx < skills.length; sIdx++) {
            var sk = skills[sIdx];
            if (!sk) continue;
            if (allowedSkillTypes && allowedSkillTypes.indexOf(sk.stypeId) === -1) {
                continue;
            }
            addSkillAction(sk, false);
        }

        // 3. Battle consumables from $gameParty (both MV & MZ expose $gameParty.items())
        var rawItems = null;
        if (INCLUDE_ITEMS) {
            if (typeof $gameParty.items === "function") {
                rawItems = $gameParty.items();
            } else if (typeof $gameParty.battleItems === "function") {
                rawItems = $gameParty.battleItems();
            }
        }
        if (rawItems) {
            for (var itIdx = 0; itIdx < rawItems.length; itIdx++) {
                var item = rawItems[itIdx];
                if (!item) continue;
                // occasion: 0 = Always, 1 = Battle Screen, 2 = Menu Screen, 3 = Never
                if (typeof item.occasion === "number" && item.occasion !== 0 && item.occasion !== 1) {
                    continue;
                }
                var itemTargets = validTargetsForScope(item.scope, allies, enemies);
                var itemNeedsTarget = item.scope === 1 || item.scope === 7 || item.scope === 9 || item.scope === 12;
                var qty = $gameParty.numItems(item);
                var itemUsable = qty > 0 && (typeof activeActor.canUse === "function" ? !!activeActor.canUse(item) : true);
                if (itemNeedsTarget && itemTargets.length === 0) {
                    itemUsable = false;
                }
                var itemDesc = cleanText(item.description);
                var itemScopeLbl = scopeLabel(item.scope);
                actions.push({
                    action_id: "item_" + item.id,
                    name: item.name,
                    category: inferCategory(item, false),
                    cost: {},
                    remaining_uses: qty,
                    usable: itemUsable,
                    description: itemScopeLbl ? (itemScopeLbl + (itemDesc ? " " + itemDesc : "")) : itemDesc,
                    valid_targets: itemTargets,
                    extra: { item_id: item.id, scope: item.scope }
                });
            }
        }

        var turnNumber = typeof $gameTroop.turnCount === "function" ? Math.max(1, $gameTroop.turnCount() + 1) : 1;
        var activeTp = typeof activeActor.tp === "number" ? activeActor.tp : 0;
        var activeMaxTp = typeof activeActor.maxTp === "function" ? activeActor.maxTp() : 100;

        return {
            seq: bridge.seq,
            awaiting_input: true,
            engine: "rpgmaker_mvz",
            game_rules:
                "当前游戏基于 RPG Maker MV/MZ 回合制引擎。你正在为当前行动角色 " +
                activeActor.name() +
                "（ally_" +
                activeActorIndex +
                "）下达本回合指令。请结合敌我 HP/MP/TP、异常状态、原版技能/道具描述与战斗日志选择最优合法动作；若我方血量危险优先治疗或防御，多怪优先全体技能，单体技能必须从 valid_targets 中选择准确目标。",
            state: {
                battle_id: bridge.battleId,
                turn: turnNumber,
                is_boss_battle: isBossBattle(allies, enemies),
                resources: {
                    MP: activeActor.mp,
                    max_MP: activeActor.mmp,
                    TP: activeTp,
                    max_TP: activeMaxTp
                },
                allies: allies,
                enemies: enemies,
                available_actions: actions,
                recent_events: bridge.recentEvents.slice(-10),
                extra_context:
                    "当前行动角色: " +
                    activeActor.name() +
                    " (ally_" +
                    activeActorIndex +
                    ", HP " +
                    activeActor.hp +
                    "/" +
                    activeActor.mhp +
                    ", MP " +
                    activeActor.mp +
                    "/" +
                    activeActor.mmp +
                    ", TP " +
                    activeTp +
                    ")"
            }
        };
    }

    function writeIdleState() {
        try {
            writeJsonAtomic(STATE_PATH, STATE_TMP_PATH, {
                seq: bridge.seq,
                awaiting_input: false,
                engine: "rpgmaker_mvz"
            });
        } catch (_err) {
            // Ignore write errors on shutdown
        }
    }

    function applyCommandToScene(scene, cmd) {
        var action = BattleManager.inputtingAction();
        if (!action || !cmd || !cmd.action_id) {
            return false;
        }

        var activeActor = typeof BattleManager.actor === "function" ? BattleManager.actor() : null;
        var actionId = String(cmd.action_id);
        if (actionId.indexOf("skill_") === 0) {
            var skillId = parseInt(actionId.slice(6), 10);
            if (!skillId || isNaN(skillId)) return false;
            action.setSkill(skillId);
            if (
                activeActor &&
                typeof activeActor.setLastBattleSkill === "function" &&
                typeof $dataSkills !== "undefined" &&
                $dataSkills[skillId]
            ) {
                activeActor.setLastBattleSkill($dataSkills[skillId]);
            }
        } else if (actionId.indexOf("item_") === 0) {
            var itemId = parseInt(actionId.slice(5), 10);
            if (!itemId || isNaN(itemId)) return false;
            action.setItem(itemId);
            if (
                typeof $gameParty !== "undefined" &&
                typeof $gameParty.setLastItem === "function" &&
                typeof $dataItems !== "undefined" &&
                $dataItems[itemId]
            ) {
                $gameParty.setLastItem($dataItems[itemId]);
            }
        } else if (actionId === "guard") {
            action.setGuard();
        } else if (actionId === "attack") {
            action.setAttack();
        } else {
            return false;
        }

        if (cmd.target_id !== null && cmd.target_id !== undefined && cmd.target_id !== "") {
            var tid = String(cmd.target_id);
            var m = tid.match(/^(?:enemy|ally)_(\d+)$/);
            if (m) {
                action.setTarget(parseInt(m[1], 10));
            }
        }

        // Deactivate any open command/selection windows cleanly before advancing
        var windowsToClose = [
            scene._partyCommandWindow,
            scene._actorCommandWindow,
            scene._skillWindow,
            scene._itemWindow,
            scene._enemyWindow,
            scene._actorWindow
        ];
        for (var i = 0; i < windowsToClose.length; i++) {
            var w = windowsToClose[i];
            if (w) {
                if (typeof w.deactivate === "function") w.deactivate();
                if (typeof w.hide === "function" && w !== scene._actorCommandWindow && w !== scene._partyCommandWindow) {
                    w.hide();
                }
            }
        }

        if (typeof scene.selectNextCommand === "function") {
            scene.selectNextCommand();
        } else if (typeof BattleManager.selectNextCommand === "function") {
            BattleManager.selectNextCommand();
        }
        if (!BattleManager.isInputting() && typeof scene.endCommandSelection === "function") {
            scene.endCommandSelection();
        }
        return true;
    }

    function consumeParsedCommand(scene, cmd) {
        if (!cmd || (cmd.seq !== undefined && cmd.seq !== bridge.waitingSeq)) {
            return false;
        }
        var consumedSeq = bridge.waitingSeq;
        var applied = applyCommandToScene(scene, cmd);
        safeUnlink(COMMAND_PATH, consumedSeq);
        bridge.waitingSeq = null;
        if (applied) {
            writeIdleState();
        }
        return applied;
    }

    function tryConsumeCommand(scene) {
        if (bridge.waitingSeq === null) return false;

        if (isNwjs) {
            if (!fs.existsSync(COMMAND_PATH)) return false;
            try {
                var raw = fs.readFileSync(COMMAND_PATH, "utf8");
                if (!raw || !raw.trim()) return false;
                return consumeParsedCommand(scene, JSON.parse(raw));
            } catch (_err) {
                return false;
            }
        }

        if (useHttpBridge) {
            if (pendingHttpCommand) {
                var readyCmd = pendingHttpCommand;
                pendingHttpCommand = null;
                return consumeParsedCommand(scene, readyCmd);
            }
            if (httpPollInFlight) return false;
            httpPollInFlight = true;
            var expectedSeq = bridge.waitingSeq;
            fetch(COMMAND_PATH + "?seq=" + encodeURIComponent(String(expectedSeq)), {
                method: "GET",
                cache: "no-store"
            })
                .then(function (resp) {
                    if (resp.status !== 200) return null;
                    return resp.json();
                })
                .then(function (cmd) {
                    httpPollInFlight = false;
                    if (cmd && (cmd.seq === undefined || cmd.seq === bridge.waitingSeq)) {
                        pendingHttpCommand = cmd;
                    }
                })
                .catch(function () {
                    httpPollInFlight = false;
                });
        }
        return false;
    }

    // Hook Window_BattleLog to capture real-time combat text cleanly
    if (typeof Window_BattleLog !== "undefined" && Window_BattleLog.prototype) {
        var _Window_BattleLog_addText = Window_BattleLog.prototype.addText;
        Window_BattleLog.prototype.addText = function (text) {
            pushBattleEvent(text);
            return _Window_BattleLog_addText.call(this, text);
        };
    }

    // Hook BattleManager.setup to reset battle id & log buffer per encounter
    if (typeof BattleManager !== "undefined" && typeof BattleManager.setup === "function") {
        var _BattleManager_setup = BattleManager.setup;
        BattleManager.setup = function (troopId, canEscape, canLose) {
            bridge.battleCounter += 1;
            bridge.battleId = "rm_troop_" + troopId + "_" + bridge.battleCounter;
            bridge.recentEvents = [];
            bridge.waitingSeq = null;
            bridge.msgPauseFrames = 0;
            safeUnlink(COMMAND_PATH);
            writeIdleState();
            return _BattleManager_setup.call(this, troopId, canEscape, canLose);
        };
    }

    // =========================================================================
    // World Channel (Opt-in: strictly dormant unless world_config.json enables it)
    // =========================================================================

    var DEFAULT_WORLD_CONFIG = {
        world_enabled: false,
        story_advance: "manual",
        story_choices: "manual",
        allow_map_explore: false
    };

    var world = {
        config: {
            world_enabled: false,
            story_advance: "manual",
            story_choices: "manual",
            allow_map_explore: false
        },
        configFrames: 0,
        configLoadedOnce: false,
        seq: 0,
        lastFingerprint: "",
        lastScene: "",
        lastPhase: "",
        lastQuickKey: "",
        snapshotFrameCounter: 0,
        publishCooldown: 0,
        cmdPollFrames: 0,
        lastWorldCmdSeq: 0,
        lastSaveOpSeq: -1,
        lastSaveOpOk: -1,
        cachedSaveSlots: null,
        saveSlotsDirty: true,
        recentDialog: [],
        visitedEvents: {},
        activeNav: null,
        mapMsgPauseFrames: 0,
        wrappedGameMessage: null
    };

    function resetWorldConfigToDefault() {
        world.config = {
            world_enabled: DEFAULT_WORLD_CONFIG.world_enabled,
            story_advance: DEFAULT_WORLD_CONFIG.story_advance,
            story_choices: DEFAULT_WORLD_CONFIG.story_choices,
            allow_map_explore: DEFAULT_WORLD_CONFIG.allow_map_explore
        };
    }

    function loadWorldConfig(force) {
        if (!isNwjs || !WORLD_CONFIG_PATH) {
            resetWorldConfigToDefault();
            return world.config;
        }
        if (!force && world.configLoadedOnce) {
            world.configFrames += 1;
            if (world.configFrames < 30) {
                return world.config;
            }
        }
        world.configFrames = 0;
        world.configLoadedOnce = true;

        var wasEnabled = world.config.world_enabled;
        try {
            if (!fs.existsSync(WORLD_CONFIG_PATH)) {
                resetWorldConfigToDefault();
            } else {
                var raw = fs.readFileSync(WORLD_CONFIG_PATH, "utf8");
                var parsed = raw && raw.trim() ? JSON.parse(raw) : null;
                if (!parsed || typeof parsed !== "object" || parsed.world_enabled !== true) {
                    resetWorldConfigToDefault();
                } else {
                    var ttlSec = Number(parsed.ttl_seconds);
                    var updatedAt = Number(parsed.updated_at);
                    var expired =
                        parsed.ttl_seconds !== undefined &&
                        parsed.ttl_seconds !== null &&
                        isFinite(ttlSec) &&
                        ttlSec > 0 &&
                        isFinite(updatedAt) &&
                        updatedAt > 0 &&
                        (Date.now() / 1000 - updatedAt > ttlSec);
                    if (expired) {
                        resetWorldConfigToDefault();
                    } else {
                        var adv = String(parsed.story_advance || "manual");
                        if (adv !== "manual" && adv !== "skip_read_only" && adv !== "auto_all") {
                            adv = "manual";
                        }
                        var ch = String(parsed.story_choices || "manual");
                        if (ch !== "manual" && ch !== "confirm" && ch !== "auto") {
                            ch = "manual";
                        }
                        world.config = {
                            world_enabled: true,
                            story_advance: adv,
                            story_choices: ch,
                            allow_map_explore: parsed.allow_map_explore === true
                        };
                    }
                }
            }
        } catch (_err) {
            resetWorldConfigToDefault();
        }

        if (wasEnabled && !world.config.world_enabled) {
            world.activeNav = null;
            world.mapMsgPauseFrames = 0;
            world.lastFingerprint = "";
            world.lastQuickKey = "";
        } else if (wasEnabled !== world.config.world_enabled) {
            world.lastQuickKey = "";
        }
        return world.config;
    }

    function pushWorldDialog(text) {
        var clean = cleanText(text);
        if (!clean) return;
        world.recentDialog.push(clean);
        if (world.recentDialog.length > 12) {
            world.recentDialog = world.recentDialog.slice(-12);
        }
    }

    function ensureGameMessageHooked() {
        if (typeof $gameMessage === "undefined" || !$gameMessage || typeof $gameMessage.add !== "function") {
            return;
        }
        if ($gameMessage._autorpgAddHooked || world.wrappedGameMessage === $gameMessage) {
            return;
        }
        var origAdd = $gameMessage.add;
        $gameMessage.add = function (text) {
            pushWorldDialog(text);
            return origAdd.call(this, text);
        };
        $gameMessage._autorpgAddHooked = true;
        world.wrappedGameMessage = $gameMessage;
    }

    if (typeof Game_Message !== "undefined" && Game_Message.prototype && typeof Game_Message.prototype.add === "function") {
        var _Game_Message_add = Game_Message.prototype.add;
        Game_Message.prototype.add = function (text) {
            pushWorldDialog(text);
            return _Game_Message_add.call(this, text);
        };
        Game_Message.prototype._autorpgAddHooked = true;
    }

    function getSaveInfoForSlot(slot) {
        if (typeof DataManager === "undefined") return null;
        try {
            if (Array.isArray(DataManager._globalInfo) && DataManager._globalInfo[slot]) {
                return DataManager._globalInfo[slot];
            }
            if (typeof DataManager.savefileInfo === "function") {
                return DataManager.savefileInfo(slot) || null;
            }
            if (typeof DataManager.loadGlobalInfo === "function") {
                var infoList = DataManager.loadGlobalInfo();
                if (Array.isArray(infoList) && infoList[slot]) {
                    return infoList[slot];
                }
            }
        } catch (_err) {
            return null;
        }
        return null;
    }

    function saveSlotExists(slot) {
        if (typeof DataManager === "undefined") return false;
        try {
            if (typeof DataManager.savefileExists === "function") {
                return !!DataManager.savefileExists(slot);
            }
            if (typeof DataManager.isThisGameFile === "function") {
                return slot >= 1 ? !!DataManager.isThisGameFile(slot) : false;
            }
        } catch (_err) {
            return false;
        }
        return !!getSaveInfoForSlot(slot);
    }

    function isMapBusyForWorld(scene) {
        if (typeof $gameMap === "undefined" || typeof $gamePlayer === "undefined" || !$gameMap || !$gamePlayer) {
            return true;
        }
        if (typeof $gameMap.isEventRunning === "function" && $gameMap.isEventRunning()) {
            return true;
        }
        if (typeof $gamePlayer.isTransferring === "function" && $gamePlayer.isTransferring()) {
            return true;
        }
        if (typeof $gameMessage !== "undefined" && $gameMessage && typeof $gameMessage.isBusy === "function" && $gameMessage.isBusy()) {
            return true;
        }
        if (scene && scene._messageWindow && (scene._messageWindow.isOpen && scene._messageWindow.isOpen() || scene._messageWindow.pause)) {
            return true;
        }
        if (scene && scene.isMenuCalled && scene.isMenuCalled()) {
            return true;
        }
        if (world.activeNav !== null) {
            return true;
        }
        return false;
    }

    function canSaveInScene(sceneName, scene) {
        if (sceneName !== "Scene_Map") return false;
        if (typeof $gameSystem !== "undefined" && $gameSystem && typeof $gameSystem.isSaveEnabled === "function") {
            if (!$gameSystem.isSaveEnabled()) return false;
        }
        if (isMapBusyForWorld(scene)) return false;
        return true;
    }

    function invalidateSaveSlotsCache() {
        world.saveSlotsDirty = true;
    }

    function scanSaveSlotsCached(forceRescan) {
        if (!forceRescan && !world.saveSlotsDirty && world.cachedSaveSlots) {
            return world.cachedSaveSlots;
        }
        var maxSlots = 20;
        if (typeof DataManager !== "undefined" && typeof DataManager.maxSavefiles === "function") {
            var dmMax = parseInt(DataManager.maxSavefiles(), 10);
            if (!isNaN(dmMax) && dmMax > 0) {
                maxSlots = Math.min(20, dmMax);
            }
        }

        var slots = [];
        var hasAnySave = false;
        var firstEmptySlot = -1;

        // Include MZ autosave slot 0 when present, while keeping first_empty_slot >= 1 for manual slots
        if (saveSlotExists(0)) {
            var info0 = getSaveInfoForSlot(0);
            hasAnySave = true;
            slots.push({
                slot: 0,
                slot_index: 0,
                exists: true,
                title: info0 && info0.title ? cleanText(info0.title) : "Autosave",
                turn: 0,
                info: info0 && info0.playtime ? String(info0.playtime) : ""
            });
        }

        for (var s = 1; s <= maxSlots; s++) {
            var exists = saveSlotExists(s);
            var infoObj = exists ? getSaveInfoForSlot(s) : null;
            if (exists) {
                hasAnySave = true;
            } else if (firstEmptySlot === -1) {
                firstEmptySlot = s;
            }
            slots.push({
                slot: s,
                slot_index: s,
                exists: exists,
                title: infoObj && infoObj.title ? cleanText(infoObj.title) : "",
                turn: 0,
                info: infoObj && infoObj.playtime ? String(infoObj.playtime) : ""
            });
        }

        world.cachedSaveSlots = {
            hasAnySave: hasAnySave,
            firstEmptySlot: firstEmptySlot,
            slots: slots
        };
        world.saveSlotsDirty = false;
        return world.cachedSaveSlots;
    }

    function buildSaveSlotsSnapshot(sceneName, scene, forceRescan) {
        var scanned = scanSaveSlotsCached(!!forceRescan);
        var curTurn = 0;
        if (sceneName === "Scene_Battle" && typeof $gameTroop !== "undefined" && $gameTroop && typeof $gameTroop.turnCount === "function") {
            curTurn = $gameTroop.turnCount();
        }

        return {
            hasAnySave: scanned.hasAnySave,
            payload: {
                seq: 0,
                can_save: canSaveInScene(sceneName, scene),
                can_load: (sceneName === "Scene_Title" || sceneName === "Scene_Map" || sceneName === "Scene_Gameover") && scanned.hasAnySave,
                first_empty_slot: scanned.firstEmptySlot,
                current_turn: curTurn,
                current_phase: sceneName,
                last_op_seq: world.lastSaveOpSeq,
                last_op_ok: world.lastSaveOpOk,
                slots: scanned.slots
            }
        };
    }

    function reverseDir(d) {
        return 10 - d;
    }

    var BFS_DIRS = [
        [0, 1, 2],
        [-1, 0, 4],
        [1, 0, 6],
        [0, -1, 8]
    ];

    function stepCoords(x, y, dx, dy, d, w, h) {
        var nx, ny;
        if (typeof $gameMap.roundXWithDirection === "function" && typeof $gameMap.roundYWithDirection === "function") {
            nx = $gameMap.roundXWithDirection(x, d);
            ny = $gameMap.roundYWithDirection(y, d);
        } else {
            nx = x + dx;
            ny = y + dy;
        }
        if (nx < 0 || ny < 0 || nx >= w || ny >= h) return null;
        return [nx, ny];
    }

    function buildBlockingEventSet(w) {
        var blocked = {};
        if (typeof $gameMap === "undefined" || !$gameMap || typeof $gameMap.events !== "function") {
            return blocked;
        }
        var evs = $gameMap.events() || [];
        for (var i = 0; i < evs.length; i++) {
            var ev = evs[i];
            if (!ev || ev._erased) continue;
            var normalPriority = typeof ev.isNormalPriority === "function" ? !!ev.isNormalPriority() : false;
            var through = typeof ev.isThrough === "function" ? !!ev.isThrough() : false;
            if (normalPriority && !through) {
                blocked[ev.y * w + ev.x] = true;
            }
        }
        return blocked;
    }

    function computeMapBfs(startX, startY, maxNodes) {
        var limit = maxNodes || 1500;
        var w = typeof $gameMap.width === "function" ? $gameMap.width() : 0;
        var h = typeof $gameMap.height === "function" ? $gameMap.height() : 0;
        var dist = {};
        var firstDir = {};
        if (w <= 0 || h <= 0) {
            return { width: w, height: h, dist: dist, firstDir: firstDir };
        }
        var blocked = buildBlockingEventSet(w);
        var hasPassable = typeof $gameMap.isPassable === "function";
        var startKey = startY * w + startX;
        dist[startKey] = 0;
        var qx = [startX];
        var qy = [startY];
        var head = 0;
        var visitedCount = 1;

        while (head < qx.length && visitedCount < limit) {
            var cx = qx[head];
            var cy = qy[head];
            head += 1;
            var cKey = cy * w + cx;
            var cDist = dist[cKey];

            for (var i = 0; i < BFS_DIRS.length; i++) {
                var dx = BFS_DIRS[i][0];
                var dy = BFS_DIRS[i][1];
                var d = BFS_DIRS[i][2];
                var nextPos = stepCoords(cx, cy, dx, dy, d, w, h);
                if (!nextPos) continue;
                var nx = nextPos[0];
                var ny = nextPos[1];
                var nKey = ny * w + nx;
                if (dist[nKey] !== undefined) continue;
                if (blocked[nKey]) continue;
                if (hasPassable) {
                    if (!$gameMap.isPassable(cx, cy, d) || !$gameMap.isPassable(nx, ny, reverseDir(d))) {
                        continue;
                    }
                }
                dist[nKey] = cDist + 1;
                firstDir[nKey] = cDist === 0 ? d : firstDir[cKey];
                qx.push(nx);
                qy.push(ny);
                visitedCount += 1;
                if (visitedCount >= limit) break;
            }
        }

        return { width: w, height: h, dist: dist, firstDir: firstDir };
    }

    function measureEventReachability(evX, evY, bfs) {
        var w = bfs.width;
        var h = bfs.height;
        if (w <= 0 || h <= 0) {
            return { reachable: false, distance: -1, approachX: -1, approachY: -1 };
        }
        var evKey = evY * w + evX;
        var directDist = bfs.dist[evKey];

        var bestAdjDist = -1;
        var bestAdjX = -1;
        var bestAdjY = -1;
        for (var i = 0; i < BFS_DIRS.length; i++) {
            var nextPos = stepCoords(evX, evY, BFS_DIRS[i][0], BFS_DIRS[i][1], BFS_DIRS[i][2], w, h);
            if (!nextPos) continue;
            var ax = nextPos[0];
            var ay = nextPos[1];
            var aDist = bfs.dist[ay * w + ax];
            if (aDist !== undefined && (bestAdjDist === -1 || aDist < bestAdjDist)) {
                bestAdjDist = aDist;
                bestAdjX = ax;
                bestAdjY = ay;
            }
        }

        if (directDist !== undefined) {
            return {
                reachable: true,
                distance: directDist,
                directReachable: true,
                approachX: directDist === 0 ? evX : (bestAdjX !== -1 ? bestAdjX : evX),
                approachY: directDist === 0 ? evY : (bestAdjY !== -1 ? bestAdjY : evY)
            };
        }
        if (bestAdjDist !== -1) {
            return {
                reachable: true,
                distance: bestAdjDist + 1,
                directReachable: false,
                approachX: bestAdjX,
                approachY: bestAdjY
            };
        }
        return { reachable: false, distance: -1, directReachable: false, approachX: -1, approachY: -1 };
    }

    function inspectEventPageCommands(page) {
        var list = page && Array.isArray(page.list) ? page.list : [];
        var hasExecutable = false;
        var tags = [];
        var tagSet = {};
        var hasTransfer = false;
        var targetMapId = 0;

        function addTag(t) {
            if (!tagSet[t]) {
                tagSet[t] = true;
                tags.push(t);
            }
        }

        for (var i = 0; i < list.length; i++) {
            var cmd = list[i];
            if (!cmd || cmd.code === 0 || cmd.code === 108 || cmd.code === 408) {
                continue;
            }
            hasExecutable = true;
            var code = cmd.code;
            if (code === 201) {
                hasTransfer = true;
                addTag("transfer");
                if (Array.isArray(cmd.parameters)) {
                    if (cmd.parameters[0] === 0) {
                        targetMapId = parseInt(cmd.parameters[1], 10) || 0;
                    } else if (cmd.parameters[0] === 1 && typeof $gameVariables !== "undefined" && typeof $gameVariables.value === "function") {
                        targetMapId = parseInt($gameVariables.value(cmd.parameters[1]), 10) || 0;
                    }
                }
            } else if (code === 125) {
                addTag("gold");
            } else if (code === 126 || code === 127 || code === 128) {
                addTag("item");
            } else if (code === 302) {
                addTag("shop");
            } else if (code === 314) {
                addTag("heal");
            } else if (code === 301) {
                addTag("battle");
            } else if (code === 101) {
                addTag("talk");
            } else if (code === 102) {
                addTag("choice");
            }
        }

        return {
            hasExecutable: hasExecutable,
            hasTransfer: hasTransfer,
            targetMapId: targetMapId,
            tags: tags
        };
    }

    function hasRecoverHpEffect(obj) {
        if (!obj || !Array.isArray(obj.effects)) return false;
        for (var i = 0; i < obj.effects.length; i++) {
            var ef = obj.effects[i];
            if (ef && ef.code === 11 && ((Number(ef.value1) || 0) > 0 || (Number(ef.value2) || 0) > 0)) {
                return true;
            }
        }
        return false;
    }

    function isOutOfBattleHealObj(obj) {
        if (!obj) return false;
        var scope = obj.scope;
        if (scope !== 7 && scope !== 8 && scope !== 11) return false;
        var hasHealDamage = !!(obj.damage && obj.damage.type === 3);
        var hasHealEffect = hasRecoverHpEffect(obj);
        if (!hasHealDamage && !hasHealEffect) return false;
        var occ = typeof obj.occasion === "number" ? obj.occasion : 0;
        return occ === 0 || occ === 2;
    }

    function findOutOfBattleHealSource(requireTargetInjured) {
        if (typeof $gameParty === "undefined" || !$gameParty) return null;
        var members = typeof $gameParty.members === "function"
            ? $gameParty.members()
            : (typeof $gameParty.battleMembers === "function" ? $gameParty.battleMembers() : []);
        var injured = [];
        for (var mIdx = 0; mIdx < members.length; mIdx++) {
            var mem = members[mIdx];
            if (!mem) continue;
            var memAlive = typeof mem.isAlive === "function" ? mem.isAlive() : mem.hp > 0;
            if (memAlive && mem.hp < mem.mhp) {
                injured.push(mem);
            }
        }
        var mustMatchInjured = !!requireTargetInjured || injured.length > 0;

        // 1. Prefer usable party recovery skills
        for (var i = 0; i < members.length; i++) {
            var actor = members[i];
            if (!actor || (typeof actor.isAlive === "function" ? !actor.isAlive() : actor.hp <= 0)) continue;
            var skills = typeof actor.skills === "function" ? actor.skills() : [];
            for (var s = 0; s < skills.length; s++) {
                var sk = skills[s];
                if (!isOutOfBattleHealObj(sk)) continue;
                // Self-only heal (scope === 11) is ONLY valid when the caster itself is injured
                if (sk.scope === 11 && mustMatchInjured && actor.hp >= actor.mhp) {
                    continue;
                }
                var usable = typeof actor.canUse === "function"
                    ? !!actor.canUse(sk)
                    : (actor.mp >= (typeof actor.skillMpCost === "function" ? actor.skillMpCost(sk) : (sk.mpCost || 0)));
                if (usable) {
                    return { kind: "skill", caster: actor, obj: sk };
                }
            }
        }

        // 2. Fall back to usable recovery items
        var items = typeof $gameParty.items === "function" ? $gameParty.items() : [];
        for (var j = 0; j < items.length; j++) {
            var it = items[j];
            if (!isOutOfBattleHealObj(it)) continue;
            var qty = typeof $gameParty.numItems === "function" ? $gameParty.numItems(it) : 0;
            if (qty <= 0) continue;
            var itemCaster = injured.length > 0 ? injured[0] : (members[0] || null);
            if (it.scope === 11 && mustMatchInjured && (!itemCaster || itemCaster.hp >= itemCaster.mhp)) {
                continue;
            }
            return { kind: "item", caster: itemCaster, obj: it };
        }
        return null;
    }

    function buildMapExploreSnapshot(sceneName, scene) {
        var emptyExplore = {
            seq: 0,
            active: false,
            awaiting_explore: false,
            map_id: 0,
            map_name: "",
            player_x: 0,
            player_y: 0,
            player_dir: 2,
            gold: 0,
            can_save: false,
            needs_heal: false,
            can_heal_out_of_battle: false,
            party: [],
            recent_dialog: world.recentDialog.slice(-12),
            events: [],
            exits: []
        };

        if (sceneName !== "Scene_Map" || isMapBusyForWorld(scene)) {
            return emptyExplore;
        }

        var mapId = typeof $gameMap.mapId === "function" ? $gameMap.mapId() : 0;
        var mapName = "";
        if (typeof $gameMap.displayName === "function" && $gameMap.displayName()) {
            mapName = cleanText($gameMap.displayName());
        } else if (typeof $dataMapInfos !== "undefined" && $dataMapInfos && $dataMapInfos[mapId] && $dataMapInfos[mapId].name) {
            mapName = cleanText($dataMapInfos[mapId].name);
        }

        var px = typeof $gamePlayer.x === "number" ? $gamePlayer.x : 0;
        var py = typeof $gamePlayer.y === "number" ? $gamePlayer.y : 0;
        var pdir = typeof $gamePlayer.direction === "function" ? $gamePlayer.direction() : ($gamePlayer._direction || 2);
        var gold = typeof $gameParty !== "undefined" && $gameParty && typeof $gameParty.gold === "function" ? $gameParty.gold() : 0;

        var partyMembers = typeof $gameParty !== "undefined" && $gameParty
            ? (typeof $gameParty.members === "function" ? $gameParty.members() : (typeof $gameParty.battleMembers === "function" ? $gameParty.battleMembers() : []))
            : [];
        var partyList = [];
        var needsHeal = false;
        for (var p = 0; p < partyMembers.length; p++) {
            var a = partyMembers[p];
            if (!a) continue;
            var hp = Number(a.hp) || 0;
            var mhp = Number(a.mhp) || 1;
            if (hp > 0 && hp * 100 < mhp * 70) {
                needsHeal = true;
            }
            partyList.push({
                name: typeof a.name === "function" ? a.name() : String(a._name || ""),
                lv: typeof a.level === "number" ? a.level : (a._level || 1),
                hp: hp,
                max_hp: mhp,
                mp: Number(a.mp) || 0,
                max_mp: Number(a.mmp) || 0,
                buffs: collectBuffs(a)
            });
        }

        var bfs = computeMapBfs(px, py, 1500);
        var rawEvents = typeof $gameMap.events === "function" ? ($gameMap.events() || []) : [];
        var events = [];
        var exits = [];

        for (var eIdx = 0; eIdx < rawEvents.length; eIdx++) {
            var ev = rawEvents[eIdx];
            if (!ev || ev._erased) continue;
            var page = typeof ev.page === "function" ? ev.page() : ev._page;
            if (!page) continue;
            var info = inspectEventPageCommands(page);
            if (!info.hasExecutable) continue;

            var evId = typeof ev.eventId === "function" ? ev.eventId() : (ev._eventId || 0);
            var evData = typeof ev.event === "function" ? ev.event() : null;
            var evName = cleanText((evData && evData.name) || ev._name || ("Event#" + evId));
            var evTrigger = typeof ev.trigger === "function" ? ev.trigger() : (typeof page.trigger === "number" ? page.trigger : 0);
            var reach = measureEventReachability(ev.x, ev.y, bfs);
            var visited = !!world.visitedEvents[mapId + ":" + evId];

            if (info.hasTransfer) {
                exits.push({
                    event_id: evId,
                    name: evName,
                    x: ev.x,
                    y: ev.y,
                    distance: reach.distance,
                    reachable: reach.reachable,
                    target_map_id: info.targetMapId,
                    visited: visited
                });
            } else {
                events.push({
                    event_id: evId,
                    name: evName,
                    x: ev.x,
                    y: ev.y,
                    distance: reach.distance,
                    reachable: reach.reachable,
                    trigger: evTrigger,
                    tags: info.tags,
                    visited: visited
                });
            }
        }

        function sortMapItems(a, b) {
            if (a.reachable !== b.reachable) return a.reachable ? -1 : 1;
            if (a.distance !== b.distance) return a.distance - b.distance;
            return a.event_id - b.event_id;
        }
        events.sort(sortMapItems);
        exits.sort(sortMapItems);

        return {
            seq: 0,
            active: true,
            awaiting_explore: !!world.config.allow_map_explore,
            map_id: mapId,
            map_name: mapName,
            player_x: px,
            player_y: py,
            player_dir: pdir,
            gold: gold,
            can_save: canSaveInScene(sceneName, scene),
            needs_heal: needsHeal,
            can_heal_out_of_battle: findOutOfBattleHealSource() !== null,
            party: partyList,
            recent_dialog: world.recentDialog.slice(-12),
            events: events,
            exits: exits
        };
    }

    function getChoiceWindow(scene) {
        return (
            (scene && scene._choiceListWindow) ||
            (scene && scene._messageWindow && (scene._messageWindow._choiceListWindow || scene._messageWindow._choiceWindow)) ||
            null
        );
    }

    function isChoiceWindowReady(scene) {
        var choiceWin = getChoiceWindow(scene);
        if (!choiceWin) return true; // Headless mock without a UI choice window
        var activeOk = choiceWin.active === undefined ? true : !!choiceWin.active;
        var openOk =
            typeof choiceWin.isOpen === "function"
                ? !!choiceWin.isOpen()
                : (choiceWin.openness === undefined ? true : choiceWin.openness >= 255);
        return activeOk && openOk;
    }

    function isSceneChangingNow() {
        return (
            typeof SceneManager !== "undefined" &&
            typeof SceneManager.isSceneChanging === "function" &&
            !!SceneManager.isSceneChanging()
        );
    }

    function buildDialogSnapshot(sceneName, scene) {
        var inactive = {
            seq: 0,
            active: false,
            awaiting_dialog: false,
            kind: "",
            caption: "",
            options: []
        };
        if (sceneName !== "Scene_Map" || world.config.story_choices === "manual") {
            return inactive;
        }
        if (
            typeof $gameMessage === "undefined" ||
            !$gameMessage ||
            typeof $gameMessage.isChoice !== "function" ||
            !$gameMessage.isChoice() ||
            !isChoiceWindowReady(scene)
        ) {
            return inactive;
        }

        var rawChoices = typeof $gameMessage.choices === "function" ? ($gameMessage.choices() || []) : [];
        if (!rawChoices.length) {
            return inactive;
        }
        var options = [];
        for (var i = 0; i < rawChoices.length; i++) {
            options.push({
                index: i,
                label: cleanText(rawChoices[i])
            });
        }

        var caption = "";
        if (typeof $gameMessage.allText === "function") {
            caption = cleanText($gameMessage.allText());
        }
        if (!caption && world.recentDialog.length > 0) {
            caption = world.recentDialog.slice(-3).join(" ");
        }

        return {
            seq: 0,
            active: true,
            awaiting_dialog: true,
            kind: "rm_choice",
            caption: caption,
            options: options
        };
    }

    function buildWorldEnvelope(sceneName, scene, forceRescanSaves) {
        var saveScan = buildSaveSlotsSnapshot(sceneName, scene, !!forceRescanSaves);
        var dialogSnap = buildDialogSnapshot(sceneName, scene);
        var mapSnap = buildMapExploreSnapshot(sceneName, scene);

        var titleSnap = {
            seq: 0,
            active: sceneName === "Scene_Title",
            awaiting_title: sceneName === "Scene_Title",
            has_saves: saveScan.hasAnySave
        };

        var phase = "idle";
        if (sceneName === "Scene_Title") {
            phase = "title";
        } else if (sceneName === "Scene_Battle") {
            phase = "battle";
        } else if (sceneName === "Scene_Gameover") {
            phase = "gameover";
        } else if (sceneName === "Scene_Map") {
            if (dialogSnap.active) {
                phase = "dialog_choice";
            } else if (mapSnap.active) {
                phase = mapSnap.awaiting_explore ? "map_explore" : "idle";
            } else {
                phase = "busy";
            }
        }

        return {
            seq: 0,
            engine: "rpgmaker_mvz",
            scene: sceneName,
            phase: phase,
            title: titleSnap,
            save_slots: saveScan.payload,
            dialog: dialogSnap,
            map_explore: mapSnap
        };
    }

    function computeQuickWorldKey(sceneName, scene) {
        var mapId = typeof $gameMap !== "undefined" && $gameMap && typeof $gameMap.mapId === "function" ? $gameMap.mapId() : 0;
        var px = typeof $gamePlayer !== "undefined" && $gamePlayer ? $gamePlayer.x : 0;
        var py = typeof $gamePlayer !== "undefined" && $gamePlayer ? $gamePlayer.y : 0;
        var busy = sceneName === "Scene_Map" ? (isMapBusyForWorld(scene) ? 1 : 0) : 0;
        var choiceReady =
            sceneName === "Scene_Map" &&
            world.config.story_choices !== "manual" &&
            typeof $gameMessage !== "undefined" &&
            $gameMessage &&
            typeof $gameMessage.isChoice === "function" &&
            $gameMessage.isChoice() &&
            isChoiceWindowReady(scene)
                ? 1
                : 0;
        return (
            sceneName +
            "|" +
            mapId +
            "|" +
            px +
            "," +
            py +
            "|" +
            busy +
            "|" +
            choiceReady +
            "|" +
            (world.activeNav ? 1 : 0) +
            "|" +
            (world.config.allow_map_explore ? 1 : 0) +
            "|" +
            world.config.story_choices +
            "|" +
            world.lastSaveOpSeq +
            "|" +
            world.lastSaveOpOk +
            "|" +
            world.recentDialog.length
        );
    }

    function publishWorldState(sceneName, scene, force) {
        if (!world.config.world_enabled || !isNwjs || !WORLD_STATE_PATH) {
            return false;
        }
        // O(1) pre-throttle: avoid rebuilding 1500-tile BFS or scanning saves every frame at 60fps
        var quickKey = computeQuickWorldKey(sceneName, scene);
        if (!force && sceneName === world.lastScene && quickKey === world.lastQuickKey && world.snapshotFrameCounter < 15) {
            world.snapshotFrameCounter += 1;
            if (world.publishCooldown > 0) world.publishCooldown -= 1;
            return false;
        }
        world.snapshotFrameCounter = 0;
        world.lastQuickKey = quickKey;

        var env = buildWorldEnvelope(sceneName, scene, false);
        var fp = JSON.stringify(env);
        var criticalChange =
            force ||
            sceneName !== world.lastScene ||
            env.phase !== world.lastPhase ||
            env.dialog.active;

        if (!force && fp === world.lastFingerprint) {
            if (world.publishCooldown > 0) world.publishCooldown -= 1;
            return false;
        }
        if (!criticalChange && world.publishCooldown > 0) {
            world.publishCooldown -= 1;
            return false;
        }

        // Keep emitted world_state.seq >= lastWorldCmdSeq so a restarted Python adapter never gets commands swallowed
        world.seq = Math.max(world.seq + 1, world.lastWorldCmdSeq);
        env.seq = world.seq;
        env.title.seq = world.seq;
        env.save_slots.seq = world.seq;
        env.dialog.seq = world.seq;
        env.map_explore.seq = world.seq;

        try {
            writeJsonAtomic(WORLD_STATE_PATH, WORLD_STATE_TMP_PATH, env);
            world.lastFingerprint = fp;
            world.lastScene = sceneName;
            world.lastPhase = env.phase;
            world.publishCooldown = 6;
            return true;
        } catch (_err) {
            return false;
        }
    }

    function findMapEventById(eventId) {
        if (typeof $gameMap === "undefined" || !$gameMap) return null;
        if (typeof $gameMap.event === "function") {
            var direct = $gameMap.event(eventId);
            if (direct) return direct;
        }
        if (typeof $gameMap.events === "function") {
            var evs = $gameMap.events() || [];
            for (var i = 0; i < evs.length; i++) {
                var ev = evs[i];
                if (ev && (typeof ev.eventId === "function" ? ev.eventId() : ev._eventId) === eventId) {
                    return ev;
                }
            }
        }
        return null;
    }

    function turnPlayerToward(ev) {
        if (typeof $gamePlayer === "undefined" || !$gamePlayer || !ev) return;
        if (typeof $gamePlayer.turnTowardCharacter === "function") {
            $gamePlayer.turnTowardCharacter(ev);
            return;
        }
        var dx = ev.x - $gamePlayer.x;
        var dy = ev.y - $gamePlayer.y;
        var dir = 0;
        if (Math.abs(dx) >= Math.abs(dy)) {
            dir = dx > 0 ? 6 : (dx < 0 ? 4 : 0);
        } else {
            dir = dy > 0 ? 2 : (dy < 0 ? 8 : 0);
        }
        if (dir > 0 && typeof $gamePlayer.setDirection === "function") {
            $gamePlayer.setDirection(dir);
        }
    }

    function markEventVisited(eventId) {
        if (typeof $gameMap === "undefined" || !$gameMap) return;
        var mapId = typeof $gameMap.mapId === "function" ? $gameMap.mapId() : 0;
        world.visitedEvents[mapId + ":" + eventId] = true;
    }

    function computeStepDirectionTo(tx, ty) {
        if (typeof $gamePlayer === "undefined" || !$gamePlayer) return 0;
        // Prefer global bounded BFS shortest-path step to prevent 2-tile oscillation around large walls
        // where MV/MZ native findDirectionTo (searchLimit=12) greedily bounces back and forth.
        var bfs = computeMapBfs($gamePlayer.x, $gamePlayer.y, 1500);
        if (bfs.width > 0) {
            var key = ty * bfs.width + tx;
            if (bfs.firstDir[key]) {
                return bfs.firstDir[key];
            }
        }
        if (typeof $gamePlayer.findDirectionTo === "function") {
            return $gamePlayer.findDirectionTo(tx, ty) || 0;
        }
        return 0;
    }

    function updateActiveNavigation(scene) {
        var nav = world.activeNav;
        if (!nav) return;

        nav.totalFrames = (nav.totalFrames || 0) + 1;
        var maxTotalFrames = nav.maxTotalFrames || 600;
        var maxTotalSteps = nav.maxTotalSteps || 80;

        if (
            typeof $gameMap === "undefined" ||
            typeof $gamePlayer === "undefined" ||
            !$gameMap ||
            !$gamePlayer ||
            (typeof $gameMap.isEventRunning === "function" && $gameMap.isEventRunning()) ||
            (typeof $gamePlayer.isTransferring === "function" && $gamePlayer.isTransferring()) ||
            (typeof $gameMessage !== "undefined" && $gameMessage && typeof $gameMessage.isBusy === "function" && $gameMessage.isBusy())
        ) {
            if (nav.eventId) markEventVisited(nav.eventId);
            world.activeNav = null;
            publishWorldState("Scene_Map", scene, true);
            return;
        }

        if ($gamePlayer.x === nav.targetX && $gamePlayer.y === nav.targetY) {
            world.activeNav = null;
            if (nav.type === "interact_event") {
                var ev = findMapEventById(nav.eventId);
                markEventVisited(nav.eventId);
                if (ev && !ev._erased) {
                    if (nav.trigger === 0) {
                        turnPlayerToward(ev);
                    }
                    if (typeof ev.start === "function") {
                        ev.start();
                    }
                }
            }
            publishWorldState("Scene_Map", scene, true);
            return;
        }

        if ($gamePlayer.x !== nav.lastX || $gamePlayer.y !== nav.lastY) {
            nav.lastX = $gamePlayer.x;
            nav.lastY = $gamePlayer.y;
            nav.stepFrames = 0;
            nav.totalSteps = (nav.totalSteps || 0) + 1;
        } else {
            nav.stepFrames += 1;
        }

        if (nav.stepFrames > 180 || nav.totalFrames > maxTotalFrames || (nav.totalSteps || 0) > maxTotalSteps) {
            world.activeNav = null;
            publishWorldState("Scene_Map", scene, true);
            return;
        }

        if (typeof $gamePlayer.isMoving === "function" && $gamePlayer.isMoving()) {
            return;
        }

        var dir = computeStepDirectionTo(nav.targetX, nav.targetY);
        if (!dir) {
            world.activeNav = null;
            publishWorldState("Scene_Map", scene, true);
            return;
        }
        if (typeof $gamePlayer.moveStraight === "function") {
            $gamePlayer.moveStraight(dir);
        } else {
            world.activeNav = null;
        }
    }

    function executeRecoverHeal() {
        if (typeof $gameParty === "undefined" || !$gameParty) return false;
        var members = typeof $gameParty.members === "function"
            ? $gameParty.members()
            : (typeof $gameParty.battleMembers === "function" ? $gameParty.battleMembers() : []);
        var injured = [];
        for (var i = 0; i < members.length; i++) {
            var m = members[i];
            if (!m) continue;
            var alive = typeof m.isAlive === "function" ? m.isAlive() : m.hp > 0;
            if (alive && m.hp < m.mhp) {
                injured.push(m);
            }
        }
        if (!injured.length) return false;

        injured.sort(function (a, b) {
            return (a.hp / Math.max(1, a.mhp)) - (b.hp / Math.max(1, b.mhp));
        });

        var src = findOutOfBattleHealSource(true);
        if (!src) return false;

        var obj = src.obj;
        var targets;
        if (obj.scope === 11) {
            if (!src.caster || src.caster.hp >= src.caster.mhp) return false;
            targets = [src.caster];
        } else if (obj.scope === 8) {
            targets = injured;
        } else {
            targets = [injured[0]];
        }

        // Pay skill or consumable item cost
        if (src.kind === "skill" && src.caster) {
            if (typeof src.caster.paySkillCost === "function") {
                src.caster.paySkillCost(obj);
            } else {
                var mpCost = typeof src.caster.skillMpCost === "function" ? src.caster.skillMpCost(obj) : (obj.mpCost || 0);
                src.caster.mp = Math.max(0, (src.caster.mp || 0) - mpCost);
            }
        } else if (src.kind === "item" && obj.consumable !== false) {
            if (typeof $gameParty.consumeItem === "function") {
                $gameParty.consumeItem(obj);
            } else if (typeof $gameParty.loseItem === "function") {
                $gameParty.loseItem(obj, 1);
            }
        }

        // Apply via standard Game_Action when available; track per-target completion/HP delta so a post-apply error never double-heals
        var appliedMask = [];
        var nativeAttempted = false;
        if (typeof Game_Action === "function" && src.caster) {
            nativeAttempted = true;
            try {
                var act = new Game_Action(src.caster);
                if (src.kind === "skill") act.setSkill(obj.id);
                else act.setItem(obj.id);
                for (var tIdx = 0; tIdx < targets.length; tIdx++) {
                    var tgtNative = targets[tIdx];
                    var hpBefore = tgtNative.hp;
                    try {
                        act.apply(tgtNative);
                        appliedMask[tIdx] = true;
                    } catch (_applyErr) {
                        if (tgtNative.hp !== hpBefore) {
                            appliedMask[tIdx] = true;
                        }
                    }
                }
            } catch (_err) {
                // Only targets not yet applied will fall back below
            }
        }

        var anyFallbackNeeded = !nativeAttempted;
        if (nativeAttempted) {
            for (var chk = 0; chk < targets.length; chk++) {
                if (!appliedMask[chk]) {
                    anyFallbackNeeded = true;
                    break;
                }
            }
        }

        if (anyFallbackNeeded) {
            var formulaAmt = 0;
            if (obj.damage && obj.damage.type === 3 && obj.damage.formula) {
                var numMatch = String(obj.damage.formula).match(/(\d+)/);
                if (numMatch) formulaAmt = parseInt(numMatch[1], 10) || 0;
            }
            for (var k = 0; k < targets.length; k++) {
                if (appliedMask[k]) continue;
                var tgt = targets[k];
                var effectGain = 0;
                if (Array.isArray(obj.effects)) {
                    for (var efIdx = 0; efIdx < obj.effects.length; efIdx++) {
                        var ef = obj.effects[efIdx];
                        if (ef && ef.code === 11) {
                            effectGain += Math.floor((tgt.mhp || 0) * (Number(ef.value1) || 0) + (Number(ef.value2) || 0));
                        }
                    }
                }
                var gain = effectGain > 0 ? effectGain : (formulaAmt > 0 ? formulaAmt : Math.max(1, Math.floor((tgt.mhp || 100) * 0.5)));
                if (typeof tgt.gainHp === "function") {
                    tgt.gainHp(gain);
                } else {
                    tgt.hp = Math.min(tgt.mhp, tgt.hp + gain);
                }
            }
        }
        return true;
    }

    function executeDialogChoiceCommand(scene, optionIndex) {
        if (world.config.story_choices === "manual") return false;
        if (
            typeof $gameMessage === "undefined" ||
            !$gameMessage ||
            typeof $gameMessage.isChoice !== "function" ||
            !$gameMessage.isChoice() ||
            !isChoiceWindowReady(scene)
        ) {
            return false;
        }
        var choices = typeof $gameMessage.choices === "function" ? ($gameMessage.choices() || []) : [];
        if (typeof optionIndex !== "number" || optionIndex < 0 || optionIndex >= choices.length) {
            return false;
        }

        var choiceWin = getChoiceWindow(scene);

        if (choiceWin && typeof choiceWin.select === "function" && typeof choiceWin.processOk === "function") {
            choiceWin.select(optionIndex);
            choiceWin.processOk();
            return true;
        }

        if (typeof $gameMessage.onChoice === "function") {
            $gameMessage.onChoice(optionIndex);
        }
        if (choiceWin) {
            if (typeof choiceWin.deactivate === "function") choiceWin.deactivate();
            if (typeof choiceWin.close === "function") choiceWin.close();
        }
        if (Array.isArray($gameMessage._choices)) {
            $gameMessage._choices = [];
        }
        if (scene && scene._messageWindow && typeof scene._messageWindow.terminateMessage === "function") {
            scene._messageWindow.terminateMessage();
        }
        return true;
    }

    function executeSaveGameCommand(sceneName, scene, cmdSeq, slot) {
        if (!canSaveInScene(sceneName, scene) || typeof slot !== "number" || slot < 1 || typeof DataManager === "undefined" || typeof DataManager.saveGame !== "function") {
            world.lastSaveOpSeq = cmdSeq;
            world.lastSaveOpOk = 0;
            invalidateSaveSlotsCache();
            publishWorldState(sceneName, scene, true);
            return false;
        }
        try {
            if (typeof $gameSystem !== "undefined" && $gameSystem && typeof $gameSystem.onBeforeSave === "function") {
                $gameSystem.onBeforeSave();
            }
            var res = DataManager.saveGame(slot);
            if (res && typeof res.then === "function") {
                res.then(function () {
                    world.lastSaveOpSeq = cmdSeq;
                    world.lastSaveOpOk = 1;
                    invalidateSaveSlotsCache();
                    publishWorldState(sceneName, scene, true);
                }).catch(function () {
                    world.lastSaveOpSeq = cmdSeq;
                    world.lastSaveOpOk = 0;
                    invalidateSaveSlotsCache();
                    publishWorldState(sceneName, scene, true);
                });
                return true;
            }
            var ok = !!res;
            if (ok && typeof StorageManager !== "undefined" && typeof StorageManager.cleanBackup === "function") {
                try { StorageManager.cleanBackup(slot); } catch (_e) {}
            }
            world.lastSaveOpSeq = cmdSeq;
            world.lastSaveOpOk = ok ? 1 : 0;
            invalidateSaveSlotsCache();
            publishWorldState(sceneName, scene, true);
            return ok;
        } catch (_err) {
            world.lastSaveOpSeq = cmdSeq;
            world.lastSaveOpOk = 0;
            invalidateSaveSlotsCache();
            publishWorldState(sceneName, scene, true);
            return false;
        }
    }

    function executeLoadGameCommand(sceneName, scene, cmdSeq, slot) {
        var allowedScene = sceneName === "Scene_Title" || sceneName === "Scene_Map" || sceneName === "Scene_Gameover";
        if (
            !allowedScene ||
            typeof slot !== "number" ||
            slot < 0 ||
            !saveSlotExists(slot) ||
            typeof DataManager === "undefined" ||
            typeof DataManager.loadGame !== "function"
        ) {
            world.lastSaveOpSeq = cmdSeq;
            world.lastSaveOpOk = 0;
            invalidateSaveSlotsCache();
            publishWorldState(sceneName, scene, true);
            return false;
        }

        function onLoadSuccess() {
            world.activeNav = null;
            world.visitedEvents = {};
            world.mapMsgPauseFrames = 0;
            if (typeof $gameSystem !== "undefined" && $gameSystem && typeof $gameSystem.onAfterLoad === "function") {
                $gameSystem.onAfterLoad();
            }
            if (
                typeof $gamePlayer !== "undefined" &&
                $gamePlayer &&
                typeof $gamePlayer.reserveTransfer === "function" &&
                typeof $gameMap !== "undefined" &&
                $gameMap &&
                typeof $gameMap.mapId === "function"
            ) {
                var dir = typeof $gamePlayer.direction === "function" ? $gamePlayer.direction() : ($gamePlayer._direction || 2);
                $gamePlayer.reserveTransfer($gameMap.mapId(), $gamePlayer.x, $gamePlayer.y, dir, 0);
            }
            world.lastSaveOpSeq = cmdSeq;
            world.lastSaveOpOk = 1;
            invalidateSaveSlotsCache();
            publishWorldState(sceneName, scene, true);
            if (typeof SceneManager !== "undefined" && typeof SceneManager.goto === "function" && typeof Scene_Map !== "undefined") {
                SceneManager.goto(Scene_Map);
            }
        }

        function onLoadFailure() {
            world.lastSaveOpSeq = cmdSeq;
            world.lastSaveOpOk = 0;
            invalidateSaveSlotsCache();
            publishWorldState(sceneName, scene, true);
        }

        try {
            var res = DataManager.loadGame(slot);
            if (res && typeof res.then === "function") {
                res.then(onLoadSuccess).catch(onLoadFailure);
                return true;
            }
            if (res) {
                onLoadSuccess();
                return true;
            }
            onLoadFailure();
            return false;
        } catch (_err) {
            onLoadFailure();
            return false;
        }
    }

    function dispatchWorldCommand(sceneName, scene, cmd) {
        if (!cmd || typeof cmd !== "object") return false;
        var cmdSeq = typeof cmd.seq === "number" ? cmd.seq : parseInt(cmd.seq, 10);
        if (isNaN(cmdSeq) || cmdSeq <= world.lastWorldCmdSeq) {
            return false;
        }
        world.lastWorldCmdSeq = cmdSeq;
        var cmdType = String(cmd.type || "");

        if (cmdType === "title_action") {
            if (sceneName !== "Scene_Title") return false;
            var act = String(cmd.action || "").toLowerCase();
            if (act === "new_game") {
                if (typeof DataManager !== "undefined" && typeof DataManager.setupNewGame === "function") {
                    DataManager.setupNewGame();
                }
                world.activeNav = null;
                world.visitedEvents = {};
                world.recentDialog = [];
                if (typeof SceneManager !== "undefined" && typeof SceneManager.goto === "function" && typeof Scene_Map !== "undefined") {
                    SceneManager.goto(Scene_Map);
                }
                return true;
            }
            return false;
        }

        if (cmdType === "save_game") {
            return executeSaveGameCommand(sceneName, scene, cmdSeq, parseInt(cmd.slot, 10));
        }

        if (cmdType === "load_game") {
            return executeLoadGameCommand(sceneName, scene, cmdSeq, parseInt(cmd.slot, 10));
        }

        if (cmdType === "refresh_saves") {
            if (typeof DataManager !== "undefined" && typeof DataManager.loadGlobalInfo === "function") {
                try { DataManager.loadGlobalInfo(); } catch (_e) {}
            }
            world.lastSaveOpSeq = cmdSeq;
            world.lastSaveOpOk = 1;
            invalidateSaveSlotsCache();
            publishWorldState(sceneName, scene, true);
            return true;
        }

        if (cmdType === "dialog_choice") {
            if (sceneName !== "Scene_Map") return false;
            var chosen = executeDialogChoiceCommand(scene, parseInt(cmd.option_index, 10));
            publishWorldState(sceneName, scene, true);
            return chosen;
        }

        if (cmdType === "interact_event") {
            if (sceneName !== "Scene_Map" || !world.config.allow_map_explore || isMapBusyForWorld(scene)) {
                return false;
            }
            var eventId = parseInt(cmd.event_id, 10);
            var ev = findMapEventById(eventId);
            if (!ev || ev._erased) return false;
            var page = typeof ev.page === "function" ? ev.page() : ev._page;
            var trigger = typeof ev.trigger === "function" ? ev.trigger() : (page && typeof page.trigger === "number" ? page.trigger : 0);
            var px = $gamePlayer.x;
            var py = $gamePlayer.y;
            var targetX = ev.x;
            var targetY = ev.y;

            var bfs = computeMapBfs(px, py, 1500);
            var reach = measureEventReachability(ev.x, ev.y, bfs);
            if (!reach.reachable) {
                return false;
            }
            if (trigger === 0 || !reach.directReachable) {
                if (reach.approachX < 0 || reach.approachY < 0) {
                    return false;
                }
                targetX = reach.approachX;
                targetY = reach.approachY;
            }

            world.activeNav = {
                type: "interact_event",
                eventId: eventId,
                targetX: targetX,
                targetY: targetY,
                trigger: trigger,
                stepFrames: 0,
                totalFrames: 0,
                totalSteps: 0,
                maxTotalSteps: 80,
                maxTotalFrames: 600,
                lastX: px,
                lastY: py
            };
            // Immediately step/trigger if already standing on target tile
            updateActiveNavigation(scene);
            return true;
        }

        if (cmdType === "move_to") {
            if (sceneName !== "Scene_Map" || !world.config.allow_map_explore || isMapBusyForWorld(scene)) {
                return false;
            }
            var tx = parseInt(cmd.x, 10);
            var ty = parseInt(cmd.y, 10);
            if (isNaN(tx) || isNaN(ty) || tx < 0 || ty < 0) return false;
            world.activeNav = {
                type: "move_to",
                eventId: 0,
                targetX: tx,
                targetY: ty,
                trigger: -1,
                stepFrames: 0,
                totalFrames: 0,
                totalSteps: 0,
                maxTotalSteps: 80,
                maxTotalFrames: 600,
                lastX: $gamePlayer.x,
                lastY: $gamePlayer.y
            };
            updateActiveNavigation(scene);
            return true;
        }

        if (cmdType === "recover_heal") {
            if (sceneName !== "Scene_Map" || !world.config.allow_map_explore || isMapBusyForWorld(scene)) {
                return false;
            }
            var healed = executeRecoverHeal();
            publishWorldState(sceneName, scene, true);
            return healed;
        }

        return false;
    }

    function pollWorldCommand(sceneName, scene) {
        if (!world.config.world_enabled || !isNwjs || !WORLD_COMMAND_PATH) {
            return false;
        }
        world.cmdPollFrames += 1;
        if (world.cmdPollFrames < POLL_FRAMES) {
            return false;
        }
        world.cmdPollFrames = 0;

        if (!fs.existsSync(WORLD_COMMAND_PATH)) {
            return false;
        }
        var parsed = null;
        try {
            var raw = fs.readFileSync(WORLD_COMMAND_PATH, "utf8");
            if (raw && raw.trim()) {
                parsed = JSON.parse(raw);
            }
        } catch (_err) {
            parsed = null;
        }
        safeUnlink(WORLD_COMMAND_PATH);
        if (!parsed) return false;
        return dispatchWorldCommand(sceneName, scene, parsed);
    }

    // Hook Scene_Title for title menu state + new_game / load_game commands
    if (typeof Scene_Title !== "undefined" && Scene_Title.prototype) {
        var _Scene_Title_start = Scene_Title.prototype.start;
        Scene_Title.prototype.start = function () {
            if (_Scene_Title_start) _Scene_Title_start.call(this);
            world.activeNav = null;
            invalidateSaveSlotsCache();
            loadWorldConfig(true);
            if (world.config.world_enabled) {
                publishWorldState("Scene_Title", this, true);
            }
        };

        var _Scene_Title_update = Scene_Title.prototype.update;
        Scene_Title.prototype.update = function () {
            if (_Scene_Title_update) _Scene_Title_update.call(this);
            if (isSceneChangingNow()) return;
            loadWorldConfig(false);
            if (!world.config.world_enabled) return;
            pollWorldCommand("Scene_Title", this);
            if (isSceneChangingNow()) return;
            publishWorldState("Scene_Title", this, false);
        };
    }

    // Hook Scene_Map for exploration, dialog choices, fine-grained story advance & save/load
    if (typeof Scene_Map !== "undefined" && Scene_Map.prototype) {
        var _Scene_Map_start = Scene_Map.prototype.start;
        Scene_Map.prototype.start = function () {
            if (_Scene_Map_start) _Scene_Map_start.call(this);
            ensureGameMessageHooked();
            world.activeNav = null;
            world.mapMsgPauseFrames = 0;
            invalidateSaveSlotsCache();
            loadWorldConfig(true);
            if (world.config.world_enabled) {
                publishWorldState("Scene_Map", this, true);
            }
        };

        var _Scene_Map_terminate = Scene_Map.prototype.terminate;
        Scene_Map.prototype.terminate = function () {
            world.activeNav = null;
            world.mapMsgPauseFrames = 0;
            if (_Scene_Map_terminate) return _Scene_Map_terminate.call(this);
        };

        var _Scene_Map_update = Scene_Map.prototype.update;
        Scene_Map.prototype.update = function () {
            if (_Scene_Map_update) _Scene_Map_update.call(this);
            if (isSceneChangingNow()) return;
            ensureGameMessageHooked();
            loadWorldConfig(false);
            // Strictly dormant in battle_only mode: never advance map messages or emit world_state.json
            if (!world.config.world_enabled) {
                world.mapMsgPauseFrames = 0;
                return;
            }

            // Fine-grained non-battle story advance: ONLY auto-advance when story_advance === "auto_all"
            if (
                world.config.story_advance === "auto_all" &&
                this._messageWindow &&
                this._messageWindow.pause &&
                typeof $gameMessage !== "undefined" &&
                $gameMessage &&
                (typeof $gameMessage.isChoice !== "function" || !$gameMessage.isChoice()) &&
                (typeof $gameMessage.isNumberInput !== "function" || !$gameMessage.isNumberInput()) &&
                (typeof $gameMessage.isItemChoice !== "function" || !$gameMessage.isItemChoice())
            ) {
                world.mapMsgPauseFrames += 1;
                if (world.mapMsgPauseFrames >= 6) {
                    world.mapMsgPauseFrames = 0;
                    this._messageWindow.pause = false;
                    if (!this._messageWindow._textState && typeof this._messageWindow.terminateMessage === "function") {
                        this._messageWindow.terminateMessage();
                    }
                }
            } else {
                world.mapMsgPauseFrames = 0;
            }

            if (world.activeNav !== null) {
                updateActiveNavigation(this);
            }

            pollWorldCommand("Scene_Map", this);
            if (isSceneChangingNow()) return;
            publishWorldState("Scene_Map", this, false);
        };
    }

    // Hook Scene_Gameover so agent can observe gameover and optionally load a save
    if (typeof Scene_Gameover !== "undefined" && Scene_Gameover.prototype) {
        var _Scene_Gameover_start = Scene_Gameover.prototype.start;
        Scene_Gameover.prototype.start = function () {
            if (_Scene_Gameover_start) _Scene_Gameover_start.call(this);
            world.activeNav = null;
            invalidateSaveSlotsCache();
            loadWorldConfig(true);
            if (world.config.world_enabled) {
                publishWorldState("Scene_Gameover", this, true);
            }
        };

        var _Scene_Gameover_update = Scene_Gameover.prototype.update;
        Scene_Gameover.prototype.update = function () {
            if (_Scene_Gameover_update) _Scene_Gameover_update.call(this);
            if (isSceneChangingNow()) return;
            loadWorldConfig(false);
            if (!world.config.world_enabled) return;
            pollWorldCommand("Scene_Gameover", this);
            if (isSceneChangingNow()) return;
            publishWorldState("Scene_Gameover", this, false);
        };
    }

    // Hook Scene_Battle lifecycle
    if (typeof Scene_Battle !== "undefined" && Scene_Battle.prototype) {
        var _Scene_Battle_start = Scene_Battle.prototype.start;
        Scene_Battle.prototype.start = function () {
            if (_Scene_Battle_start) _Scene_Battle_start.call(this);
            world.activeNav = null;
            loadWorldConfig(true);
            if (world.config.world_enabled) {
                publishWorldState("Scene_Battle", this, true);
            }
        };

        var _Scene_Battle_terminate = Scene_Battle.prototype.terminate;
        Scene_Battle.prototype.terminate = function () {
            bridge.waitingSeq = null;
            bridge.msgPauseFrames = 0;
            safeUnlink(COMMAND_PATH);
            writeIdleState();
            if (_Scene_Battle_terminate) {
                return _Scene_Battle_terminate.call(this);
            }
        };

        var _Scene_Battle_update = Scene_Battle.prototype.update;
        Scene_Battle.prototype.update = function () {
            if (_Scene_Battle_update) {
                _Scene_Battle_update.call(this);
            }

            loadWorldConfig(false);
            if (world.config.world_enabled) {
                publishWorldState("Scene_Battle", this, false);
            }

            if (!bridge.enabled) {
                if (bridge.waitingSeq !== null) {
                    bridge.waitingSeq = null;
                    writeIdleState();
                }
                bridge.msgPauseFrames = 0;
                return;
            }

            // Auto-advance non-choice battle text pauses (e.g. "Slime appeared!" / victory banners)
            if (
                AUTO_ADVANCE_MESSAGES &&
                this._messageWindow &&
                this._messageWindow.pause &&
                typeof $gameMessage !== "undefined" &&
                (typeof $gameMessage.isChoice !== "function" || !$gameMessage.isChoice()) &&
                (typeof $gameMessage.isNumberInput !== "function" || !$gameMessage.isNumberInput())
            ) {
                bridge.msgPauseFrames = (bridge.msgPauseFrames || 0) + 1;
                if (bridge.msgPauseFrames >= 12) {
                    bridge.msgPauseFrames = 0;
                    this._messageWindow.pause = false;
                    if (!this._messageWindow._textState && typeof this._messageWindow.terminateMessage === "function") {
                        this._messageWindow.terminateMessage();
                    }
                }
                return;
            } else {
                bridge.msgPauseFrames = 0;
            }

            if (typeof BattleManager === "undefined" || !BattleManager.isInputting()) {
                bridge.waitingSeq = null;
                return;
            }

            // Auto-press "Fight" on the Party Command window when AI takeover is ON
            var activeActor = BattleManager.actor();
            if (!activeActor) {
                if (
                    this._partyCommandWindow &&
                    this._partyCommandWindow.active &&
                    typeof this.commandFight === "function"
                ) {
                    if (typeof this._partyCommandWindow.deactivate === "function") {
                        this._partyCommandWindow.deactivate();
                    }
                    this.commandFight();
                }
                return;
            }

            // Waiting for Python agent response on current seq
            if (bridge.waitingSeq !== null) {
                bridge.frameCount += 1;
                if (bridge.frameCount >= POLL_FRAMES) {
                    bridge.frameCount = 0;
                    tryConsumeCommand(this);
                }
                return;
            }

            // Publish fresh battle state snapshot for the current actor
            bridge.seq += 1;
            bridge.waitingSeq = bridge.seq;
            bridge.frameCount = 0;
            if (isNwjs) {
                safeUnlink(COMMAND_PATH);
            } else {
                pendingHttpCommand = null;
            }
            try {
                var envelope = buildBattleEnvelope(activeActor);
                writeJsonAtomic(STATE_PATH, STATE_TMP_PATH, envelope);
            } catch (err) {
                console.error("[AutoRPG_Bridge] Failed to write state.json:", err);
                bridge.waitingSeq = null;
            }
        };
    }

    // In-game global hotkey (default F8) to toggle AI takeover ON/OFF seamlessly
    if (typeof document !== "undefined" && typeof document.addEventListener === "function") {
        document.addEventListener("keydown", function (event) {
            if (!event || !event.key) return;
            if (String(event.key).toLowerCase() === TOGGLE_KEY) {
                bridge.enabled = !bridge.enabled;
                if (!bridge.enabled) {
                    bridge.waitingSeq = null;
                    writeIdleState();
                }
                console.log("[AutoRPG_Bridge] AI Takeover:", bridge.enabled ? "ON" : "OFF");
            }
        });
    }

    // Export internal handle for diagnostics / automated Node.js harness tests
    if (typeof globalThis !== "undefined") {
        globalThis.__AutoRPGBridge = {
            bridge: bridge,
            world: world,
            BRIDGE_DIR: BRIDGE_DIR,
            STATE_PATH: STATE_PATH,
            COMMAND_PATH: COMMAND_PATH,
            WORLD_CONFIG_PATH: WORLD_CONFIG_PATH,
            WORLD_STATE_PATH: WORLD_STATE_PATH,
            WORLD_COMMAND_PATH: WORLD_COMMAND_PATH,
            setEnabled: function (val) {
                bridge.enabled = !!val;
                if (!bridge.enabled) {
                    bridge.waitingSeq = null;
                    writeIdleState();
                }
            },
            loadWorldConfig: loadWorldConfig,
            buildBattleEnvelope: buildBattleEnvelope,
            buildWorldEnvelope: buildWorldEnvelope
        };
    }
})();
