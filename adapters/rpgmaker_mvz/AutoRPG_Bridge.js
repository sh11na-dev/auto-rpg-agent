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
                if (enemyTpb.tpb_state === "casting") {
                    enemyIntent = "正在咏唱/蓄力准备出手";
                } else if (enemyTpb.tpb_pct >= 80) {
                    enemyIntent = "TPB " + enemyTpb.tpb_pct + "% (即将行动)";
                } else {
                    enemyIntent = "TPB " + enemyTpb.tpb_pct + "%";
                }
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

    // Hook Scene_Battle lifecycle
    if (typeof Scene_Battle !== "undefined" && Scene_Battle.prototype) {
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
            BRIDGE_DIR: BRIDGE_DIR,
            STATE_PATH: STATE_PATH,
            COMMAND_PATH: COMMAND_PATH,
            setEnabled: function (val) {
                bridge.enabled = !!val;
                if (!bridge.enabled) {
                    bridge.waitingSeq = null;
                    writeIdleState();
                }
            },
            buildBattleEnvelope: buildBattleEnvelope
        };
    }
})();
