# -*- coding: utf-8 -*-
"""reboot 2.1.5 在 KiraAI 3.x（异步会话接口）上的真框架测试。

覆盖：metadata 保留 / delete_session 模式 / sync+async 摘要 / 累积合并 /
摘要桥（不重复、不跨会话认领） / store 未变不写盘 / 3.5.x 锁内原子写 /
ADS 命令让位（看 enable_reset_command） / on.loaded 延迟探测 / async 文案。
"""
from __future__ import annotations

import asyncio
import importlib.util
import json
import os
import sys
import tempfile
import time
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS = []


def check(label, cond, detail=""):
    RESULTS.append((label, bool(cond)))
    print(("  PASS  " if cond else "  FAIL  ") + label + ((" — " + str(detail)) if detail else ""))


def find_framework():
    env = os.environ.get("KIRA_CORE_PATH") or os.environ.get("KIRA_FRAMEWORK_PATH")
    cands = [env] if env else []
    cands += ["/var/minis/shared/kira_new"]
    for c in cands:
        if c and (Path(c) / "core" / "chat" / "session_manager.py").is_file():
            return Path(c).resolve()
    return None


FW = find_framework()
if FW is None:
    print("SKIP: 未找到 KiraAI 3.x 框架源码（设置 KIRA_CORE_PATH）")
    sys.exit(0)

WORK = Path(tempfile.mkdtemp(prefix="reboot_3x_"))
for sub in ("data/config", "data/memory", "data/plugin_data"):
    (WORK / sub).mkdir(parents=True, exist_ok=True)
(WORK / "data/log.log").touch()
os.chdir(WORK)
sys.path.insert(0, str(FW))

try:
    from core.utils.path_utils import init_paths
    init_paths(data_dir=str(WORK / "data"))
except Exception:
    pass

from core.config import KiraConfig
from core.chat.session_manager import SessionManager
from core.chat.message_elements import Text
from core.chat import Session

if not hasattr(SessionManager, "update_session"):
    print("SKIP: 框架不是 3.x（缺少 update_session）")
    sys.exit(0)

from core.db.db_mgr import DatabaseManager
from core.db.service import DatabaseService
from core.provider.llm_model import LLMResponse, LLMRequest
from core.agent.message import OpenAIMessage
from core.config.config_field import build_fields


class FakeLLM:
    def __init__(self, reply="LLM-SUM"):
        self.reply = reply
        self.prompts = []

    async def chat(self, request, **kw):
        prompt = ""
        for m in getattr(request, "messages", []) or []:
            c = getattr(m, "content", "")
            if isinstance(c, str):
                prompt = c
        self.prompts.append(prompt)
        return LLMResponse(self.reply)


class FakeBuffer:
    def __init__(self): self.items = []
    def add(self, item): self.items.append(item)
    def pop(self, count=1):
        out = self.items[:count]; del self.items[:count]; return out
    def flush(self, count=None): return self.pop(len(self.items) if count is None else count)
    def get_length(self): return len(self.items)


class FakePluginMgr:
    def __init__(self):
        self.instances = {}
        self.enabled = {}
        self.configs = {}

    def has_plugin(self, pid): return pid in self.instances or pid in self.configs
    def is_plugin_enabled(self, pid): return bool(self.enabled.get(pid, True))
    def get_plugin_inst(self, pid): return self.instances.get(pid)
    @property
    def plugin_configs(self): return self.configs


class FakeToolMgr:
    def __init__(self): self.unregistered = []
    def unregister_tool(self, name): self.unregistered.append(name)


class FakeCtx:
    def __init__(self, sm, llm, plugin_mgr=None):
        self.session_mgr = sm
        self._llm = llm
        self.plugin_mgr = plugin_mgr or FakePluginMgr()
        self.tool_mgr = FakeToolMgr()
        self.sent = []
        self._buffers = {}

    def get_llm_client(self, *a, **k): return self._llm
    def get_default_llm_client(self): return self._llm
    def get_default_fast_llm_client(self): return self._llm
    def get_plugin_data_dir(self): return WORK / "data" / "plugin_data" / "reboot_plugin"

    async def send_message_chain(self, session=None, chain=None, **kw):
        text = "".join(getattr(e, "text", "") for e in (chain or []))
        self.sent.append((session, text))
        return types.SimpleNamespace(ok=True)

    def get_buffer(self, sid): return self._buffers.setdefault(sid, FakeBuffer())


def load_plugin_cls():
    spec = importlib.util.spec_from_file_location(
        "reboot_plugin", ROOT / "__init__.py", submodule_search_locations=[str(ROOT)]
    )
    mod = importlib.util.module_from_spec(spec)
    sys.modules["reboot_plugin"] = mod
    spec.loader.exec_module(mod)
    return mod.RebootPlugin


def schema_default_cfg(overrides=None):
    schema = json.loads((ROOT / "schema.json").read_text(encoding="utf-8"))
    fields = build_fields(schema)
    cfg = {}
    for field in fields:
        children = getattr(field, "fields", None)
        if children is not None:
            cfg[field.key] = {}
            for child in children:
                cfg[field.key][child.key] = child.default
        else:
            cfg[field.key] = field.default
    for dotted, value in (overrides or {}).items():
        parts = dotted.split(".")
        node = cfg
        for part in parts[:-1]:
            node = node.setdefault(part, {})
        node[parts[-1]] = value
    return cfg


def make_cmd_event(text, sid="qq:dm:10001"):
    ev = types.SimpleNamespace()
    ev.message = types.SimpleNamespace(
        chain=[Text(text)],
        sender=types.SimpleNamespace(user_id="10001", nickname="u"),
        message_id="m1",
    )
    parts = sid.split(":")
    ev.session = Session(adapter_name=parts[0], session_type=parts[1], peer_id=parts[2])
    ev.is_notice = False
    ev.sid = sid
    ev.discarded = False
    ev.stopped = False
    def discard(force=False):
        ev.discarded = True
        return True
    def stop():
        ev.stopped = True
    ev.discard = discard
    ev.stop = stop
    return ev


async def main():
    cfg = KiraConfig()
    cfg["bot_config"]["bot"]["max_memory_length"] = 50
    dbm = DatabaseManager(f"sqlite+aiosqlite:///{WORK}/data/t.db")
    await dbm.init()
    db = DatabaseService(dbm)
    await db.init_tables()
    sm = SessionManager(db=db, kira_config=cfg, event_bus=None)
    Plugin = load_plugin_cls()

    async def new_plugin(overrides=None, llm=None, plugin_mgr=None):
        c = FakeCtx(sm, llm or FakeLLM(), plugin_mgr)
        (WORK / "data" / "plugin_data" / "reboot_plugin").mkdir(parents=True, exist_ok=True)
        p = Plugin(c, schema_default_cfg(overrides))
        await p.initialize()
        return p, c

    async def seed(sid, turns=3, title="T", desc="D", caps=None):
        s = await sm.get_session(sid, ensure_session=True)
        await sm.update_session(sid, title=title, description=desc,
                                capabilities=caps or {"tts": {"enabled": False}})
        for i in range(turns):
            await sm.update_memory(sid, [
                {"role": "user", "content": f"user {i}"},
                {"role": "assistant", "content": f"assistant {i}"},
            ])
        return s

    async def content(sid):
        s = await sm.get_session(sid, ensure_session=False)
        return [list(c) for c in (s.content if s else [])]

    # 1) memory_only reset keeps metadata
    sid = "qq:dm:10001"
    await seed(sid, 3)
    p, c = await new_plugin({"section_command.enable_reboot_command": True})
    await p.handle_command(make_cmd_event("/reboot"))
    sess = await sm.get_session(sid, ensure_session=False)
    check("3x memory_only 保留标题/描述/能力",
          sess.session_title == "T" and sess.session_description == "D"
          and sess.data.get("capabilities", {}).get("tts", {}).get("enabled") is False)
    check("3x memory_only 清空内容", sess.content == [], sess.content)

    # 2) delete_session mode wipes title
    sid2 = "qq:dm:10002"
    await seed(sid2, 2)
    p2, _ = await new_plugin({"section_command.enable_reboot_command": True,
                              "section_reset.clear_mode": "delete_session"})
    await p2.handle_command(make_cmd_event("/reboot", sid2))
    sess2 = await sm.get_session(sid2, ensure_session=False)
    check("3x delete_session 模式丢标题且内容为空",
          (sess2 is None) or (sess2.session_title == "" and sess2.content == []),
          None if sess2 is None else (sess2.session_title, sess2.content))

    # 3) sync summary writes head + store
    sid3 = "qq:dm:10003"
    await seed(sid3, 2)
    llm3 = FakeLLM("SYNC-SUM-3")
    p3, _ = await new_plugin({"section_command.enable_resum_command": True,
                              "section_summary.enable_summary": True,
                              "section_summary.summarize_mode": "sync"}, llm=llm3)
    await p3.handle_command(make_cmd_event("/resume", sid3))
    ch3 = await content(sid3)
    head3 = str(ch3[0][0].get("content", "")) if ch3 else ""
    check("3x sync 摘要写入头部", "SYNC-SUM-3" in head3 and len(ch3) == 1, f"chunks={len(ch3)}")
    check("3x sync 摘要写入 store", p3._store.get(sid3) == "SYNC-SUM-3", p3._store.get(sid3))

    # 4) async summary carries old base then updates
    sid4 = "qq:dm:10004"
    await seed(sid4, 2)
    from reboot_plugin.summarizer import build_summary_chunk
    await sm.update_session(sid4, content=[build_summary_chunk("OLD-BASE")] + [
        [{"role": "user", "content": "q0"}, {"role": "assistant", "content": "a0"}]
    ])
    llm4 = FakeLLM("ASYNC-SUM-4")
    p4, _ = await new_plugin({"section_command.enable_resum_command": True,
                              "section_summary.enable_summary": True,
                              "section_summary.summarize_mode": "async"}, llm=llm4)
    await p4.handle_command(make_cmd_event("/resume", sid4))
    ch4_now = await content(sid4)
    check("3x async 立即带旧摘要", "OLD-BASE" in str(ch4_now[0][0].get("content", "")))
    for _ in range(50):
        if p4._store.get(sid4) == "ASYNC-SUM-4":
            break
        await asyncio.sleep(0.02)
    ch4 = await content(sid4)
    check("3x async 后台更新头部摘要",
          "ASYNC-SUM-4" in str(ch4[0][0].get("content", "")), str(ch4[0][0].get("content", ""))[:40])

    # 5) bridge: stored summary injected, memory untouched
    sid5 = "qq:dm:10005"
    await seed(sid5, 1)
    p5, _ = await new_plugin({})
    p5._store_set(sid5, "STORED-5")
    req5 = LLMRequest(messages=[OpenAIMessage(role="user", content="hello")])
    await p5.on_llm_request(types.SimpleNamespace(sid=sid5), req5, None)
    check("3x store 摘要桥回请求头部",
          str(req5.messages[0].content).startswith("[前情摘要|系统注入]")
          and "STORED-5" in str(req5.messages[0].content))
    check("3x 桥接不写记忆", len(await content(sid5)) == 1)

    # 6) F2: other-session summary at req head must NOT be adopted
    sid6 = "qq:dm:10006"
    await seed(sid6, 1)
    p6, _ = await new_plugin({})
    p6._store_set(sid6, "MY-OWN-6")
    other_sum = build_summary_chunk("OTHER-GROUP-SUM")[0]
    req6 = LLMRequest(messages=[OpenAIMessage(**other_sum),
                                OpenAIMessage(role="user", content="hi")])
    await p6.on_llm_request(types.SimpleNamespace(sid=sid6), req6, None)
    check("3x 不认领别的会话的摘要头", p6._store.get(sid6) == "MY-OWN-6", p6._store.get(sid6))
    check("3x req 头已有摘要时不重复注", len(req6.messages) == 2, len(req6.messages))

    # 6b) prefixed other-session summary in middle: not adopted, own store still bridged
    req6b = LLMRequest(messages=[
        OpenAIMessage(role="user", content="plain"),
        OpenAIMessage(role="user", content="[session: qq:gm:999] [前情摘要|系统注入] x\nFOREIGN"),
        OpenAIMessage(role="user", content="tail"),
    ])
    await p6.on_llm_request(types.SimpleNamespace(sid=sid6), req6b, None)
    check("3x 带别会话前缀摘要不认领", p6._store.get(sid6) == "MY-OWN-6")
    check("3x 仍桥接本会话摘要", str(req6b.messages[0].content).find("MY-OWN-6") >= 0)

    # 7) own memory head adopted + save only when changed (F3)
    sid7 = "qq:dm:10007"
    await sm.get_session(sid7, ensure_session=True)
    await sm.update_session(sid7, content=[[build_summary_chunk("MEM-HEAD-7")[0],
                                            {"role": "user", "content": "u"}]])
    p7, _ = await new_plugin({})
    saves = {"n": 0}
    orig_save = p7._store.save
    def _count_save():
        saves["n"] += 1
        return orig_save()
    p7._store.save = _count_save
    req7 = LLMRequest(messages=[OpenAIMessage(role="user", content="x")])
    await p7.on_llm_request(types.SimpleNamespace(sid=sid7), req7, None)
    check("3x 记忆头摘要写入 store", p7._store.get(sid7) == "MEM-HEAD-7")
    check("3x store 变更时只保存一次", saves["n"] == 1, saves["n"])
    await p7.on_llm_request(types.SimpleNamespace(sid=sid7), req7, None)
    check("3x 摘要未变不再写盘", saves["n"] == 1, saves["n"])

    # 7b) store 旧头 + 请求里已有新头（KSM 重排、非头部）：认领新头，不注回旧摘要
    sid7b = "qq:dm:10007"
    await sm.update_session(sid7b, content=[
        [build_summary_chunk("NEW-HEAD-7B")[0], {"role": "user", "content": "u7b"}]
    ])
    p7b, _ = await new_plugin({})
    p7b._store_set(sid7b, "OLD-STORE-7B")
    req7b = LLMRequest(messages=[
        OpenAIMessage(role="user", content="plain-first"),
        OpenAIMessage(**build_summary_chunk("NEW-HEAD-7B")[0]),
        OpenAIMessage(role="user", content="tail"),
    ])
    await p7b.on_llm_request(types.SimpleNamespace(sid=sid7b), req7b, None)
    check("3x store 旧头/请求新头（重排）→ 认领新头且不注旧摘要",
          p7b._store.get(sid7b) == "NEW-HEAD-7B" and len(req7b.messages) == 3
          and "OLD-STORE-7B" not in str(req7b.messages[0].content),
          f"store={p7b._store.get(sid7b)} len={len(req7b.messages)}")

    # 7c) store 有摘要但请求里只有别的会话摘要（无本会话摘要）：保留本会话摘要桥接
    sid7c = "qq:dm:10007"
    await sm.update_session(sid7c, content=[[{"role": "user", "content": "only-tail"}]])
    p7c, _ = await new_plugin({})
    p7c._store_set(sid7c, "OWN-STORE-7C")
    req7c = LLMRequest(messages=[
        OpenAIMessage(role="user", content="plain"),
        OpenAIMessage(**build_summary_chunk("OTHER-SESSION-SUM")[0]),
        OpenAIMessage(role="user", content="tail"),
    ])
    await p7c.on_llm_request(types.SimpleNamespace(sid=sid7c), req7c, None)
    check("3x 本会话头缺失时仍桥接 store 摘要",
          str(req7c.messages[0].content).find("OWN-STORE-7C") >= 0
          and p7c._store.get(sid7c) == "OWN-STORE-7C",
          str(req7c.messages[0].content)[:40])

    # 8) F4 atomic apply: concurrent append not lost
    sid8 = "qq:dm:10008"
    await seed(sid8, 2)
    p8, _ = await new_plugin({})
    # 去掉摘要头，使 expected_base=""
    ch8 = await content(sid8)
    await sm.update_session(sid8, content=ch8)
    orig_row = db.get_chat_session
    gate = asyncio.Event()
    started = asyncio.Event()
    once = {"v": True}
    async def slow_row(session, **kw):
        res = await orig_row(session, **kw)
        if session == sid8 and once["v"]:
            once["v"] = False
            started.set()
            await gate.wait()
        return res
    db.get_chat_session = slow_row
    t_apply = asyncio.create_task(p8._apply_summary(sid8, "", "HEAD-8"))
    await asyncio.wait_for(started.wait(), 5)
    t_append = asyncio.create_task(sm.update_memory(sid8, [
        {"role": "user", "content": "MEANWHILE-8"},
        {"role": "assistant", "content": "OK-8"},
    ]))
    await asyncio.sleep(0.05)
    gate.set()
    applied8, _ = await asyncio.wait_for(t_apply, 5)
    await asyncio.wait_for(t_append, 5)
    db.get_chat_session = orig_row
    flat8 = [m for ch in await content(sid8) for m in ch]
    check("3x 锁内写摘要保留并发 append",
          applied8 and any("MEANWHILE-8" in str(m.get("content", "")) for m in flat8))

    # 9) F5 ADS yield respects enable_reset_command + F9 late detection
    sid9 = "qq:dm:10009"
    await seed(sid9, 1)
    pm9 = FakePluginMgr()
    ads_inst = types.SimpleNamespace(reset_commands=["/resum"], enable_reset_command=False)
    pm9.instances["auto_delete_session"] = ads_inst
    p9, _ = await new_plugin({
        "section_command.enable_resum_command": True,
        "section_command.resum_commands": ["/resum", "/resume"],
    }, plugin_mgr=pm9)
    check("3x ADS 未启用重置命令时不让位", "/resum" in p9.resum_commands, p9.resum_commands)
    ads_inst.enable_reset_command = True
    pm9.configs["auto_delete_session"] = {"section_command": {"enable_reset_command": True}}
    p9._cmd = None
    await p9.refresh_ads_interop()
    check("3x ADS 启用后让位（保留自身关键词）",
          "/resum" not in p9.resum_commands and "/resume" in p9.resum_commands,
          p9.resum_commands)

    # 10) F7 async reset with only summary head doesn't claim background summary
    sid10 = "qq:dm:10010"
    await sm.get_session(sid10, ensure_session=True)
    await sm.update_session(sid10, content=[build_summary_chunk("ONLY-HEAD")])
    p10, c10 = await new_plugin({"section_command.enable_resum_command": True,
                                 "section_summary.summarize_mode": "async"})
    await p10.handle_command(make_cmd_event("/resume", sid10))
    last = c10.sent[-1][1] if c10.sent else ""
    check("3x 仅摘要头时 async 不误报后台生成",
          "后台生成" not in last and "已注入累计摘要" in last, last)

    # 11) F2 store 空 + 无摘要头的负缓存：不每请求读整段会话；事件触发重读
    sid11 = "qq:dm:10011"
    await seed(sid11, 2)
    p11, _ = await new_plugin({})
    calls11 = {"n": 0}
    orig_gs11 = sm.get_session
    async def _count_gs(*a, **k):
        calls11["n"] += 1
        return await orig_gs11(*a, **k)
    sm.get_session = _count_gs
    req11 = LLMRequest(messages=[OpenAIMessage(role="user", content="plain-11")])
    await p11.on_llm_request(types.SimpleNamespace(sid=sid11), req11, None)
    n1 = calls11["n"]
    req11b = LLMRequest(messages=[OpenAIMessage(role="user", content="plain-11b")])
    await p11.on_llm_request(types.SimpleNamespace(sid=sid11), req11b, None)
    n2 = calls11["n"]
    check("3x store 空且无摘要头时后续请求不重复读库", n1 >= 1 and n2 == n1, f"{n1}->{n2}")
    await p11._on_memory_written(types.SimpleNamespace(payload={
        "session": sid11,
        "new_memory": [[{"role": "user", "content": "external-write"}]],
    }))
    req11c = LLMRequest(messages=[OpenAIMessage(role="user", content="plain-11c")])
    await p11.on_llm_request(types.SimpleNamespace(sid=sid11), req11c, None)
    n3 = calls11["n"]
    check("3x memory_written 事件后负缓存失效（重新读一次）", n3 == n2 + 1, f"{n2}->{n3}")
    sm.get_session = orig_gs11

    # 12) F7 ADS 开关热变化后惰性刷新让位（不依赖 on.loaded 重放）
    ads_inst.enable_reset_command = False
    pm9.configs["auto_delete_session"] = {"section_command": {"enable_reset_command": False}}
    p9._ads_sync_at = 0.0
    p9._maybe_refresh_ads_interop()
    check("3x ADS 热重载关闭命令后 reboot 恢复自身关键词（惰性刷新）",
          "/resum" in p9.resum_commands and "/resume" in p9.resum_commands
          and p9._command_map.get("/resum") is True,
          p9.resum_commands)
    # 12b) ADS 再启用：handle_command 入口即惰性刷新（当前有命中也要重算让位）
    ads_inst.enable_reset_command = True
    pm9.configs["auto_delete_session"] = {"section_command": {"enable_reset_command": True}}
    p9._ads_sync_at = 0.0
    await p9.handle_command(make_cmd_event("/resum", "qq:dm:10009"))
    check("3x handle_command 入口惰性刷新（ADS 再启用后让位）",
          "/resum" not in p9.resum_commands and "/resume" in p9.resum_commands,
          p9.resum_commands)
    # 12c) 所有关键词都被让位 → 命令表为空：关闭 ADS 后仍能惰性恢复并命中
    p12, _ = await new_plugin({
        "section_command.enable_resum_command": True,
        "section_command.resum_commands": ["/resum"],
        "section_permission.reboot_enable_permission": True,
        "section_permission.reboot_allowed_users": [],
    }, plugin_mgr=pm9)
    check("3x 让位后命令表为空", not p12._command_map, p12._command_map)
    ads_inst.enable_reset_command = False
    pm9.configs["auto_delete_session"] = {"section_command": {"enable_reset_command": False}}
    p12._ads_sync_at = 0.0
    ev12 = make_cmd_event("/resum", "qq:dm:10012")
    await p12.handle_command(ev12)
    check("3x 命令表为空时 handle_command 仍惰性刷新恢复关键词",
          "/resum" in p12._command_map and ev12.stopped is True, p12._command_map)

    # 13) P1: delete_session 模式 + 摘要：自己 delete 触发的 session_deleted 事件不能清掉 store/任务
    sid13 = "qq:dm:10013"
    await seed(sid13, 2)
    old13 = [list(c) for c in (await sm.get_session(sid13, ensure_session=False)).content]
    p13, _ = await new_plugin({
        "section_command.enable_resum_command": True,
        "section_reset.clear_mode": "delete_session",
        "section_summary.enable_summary": True,
        "section_summary.summarize_mode": "sync",
        "section_debug.verbose_log": False,
    })
    await p13.handle_command(make_cmd_event("/resume", sid13))
    stored13 = p13._store.get(sid13) if p13._store else ""
    check("3x delete_session 重置后摘要写入 store", bool(stored13), stored13[:40])
    await p13._on_session_deleted(types.SimpleNamespace(payload={
        "session": sid13, "old_memory": old13}))
    check("3x delete_session 自删事件被忽略（store 保留）",
          bool(p13._store.get(sid13)), repr(p13._store.get(sid13))[:40])
    await p13._on_session_deleted(types.SimpleNamespace(payload={
        "session": sid13, "old_memory": [[{"role": "user", "content": "other"}]]}))
    check("3x 外部删除事件仍正常清空 store",
          not p13._store.get(sid13), repr(p13._store.get(sid13))[:40])

    print("=" * 60)
    failed = [r for r in RESULTS if not r[1]]
    print(f"TOTAL {len(RESULTS) - len(failed)}/{len(RESULTS)} passed")
    return 1 if failed else 0


try:
    rc = asyncio.run(main())
finally:
    import shutil
    shutil.rmtree(WORK, ignore_errors=True)
sys.exit(rc)
