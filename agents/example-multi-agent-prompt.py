import asyncio
import json
from typing import Any

from agentscope.formatter import DashScopeMultiAgentFormatter
from agentscope.message import Msg


async def example_multi_agent_prompt() -> None:
    msgs = [
        Msg("system", "你是一个名为 Bob 的智能助手", "system"),
        Msg("Alice", "嗨！", "user"),
        Msg("Bob", "嗨！很高兴见到大家。", "assistant"),
        Msg("Charlie", "我也是！顺便说一下，我是 Charlie", "assistant"),
    ]

    formatter = DashScopeMultiAgentFormatter()
    prompt: list[dict[str, Any]] = await formatter.format(msgs) # type: ignore

    print("格式化提示词：")
    print(json.dumps(prompt, indent=2, ensure_ascii=False))

    print("----------------")
    print("组合消息：")
    print(prompt[1]["content"]) # type: ignore


asyncio.run(example_multi_agent_prompt())
