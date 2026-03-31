import asyncio
import json
import os

from agentscope.agent import ReActAgent
from agentscope.formatter import DashScopeMultiAgentFormatter
from agentscope.message import Msg
from agentscope.model import DashScopeChatModel
from agentscope.pipeline import MsgHub


model = DashScopeChatModel(
    model_name="qwen-plus",
    api_key=os.environ["DASHSCOPE_API_KEY"],
)

formatter = DashScopeMultiAgentFormatter()

alice = ReActAgent(
    name="Alice",
    sys_prompt="你是一个名为 Alice 的学生",
    model=model,
    formatter=formatter,
)

bob = ReActAgent(
    name="Bob",
    sys_prompt="你是一个名为 Bob 的学生",
    model=model,
    formatter=formatter,
)

charlie = ReActAgent(
    name="Charlie",
    sys_prompt="你是一个名为 Charlie 的学生",
    model=model,
    formatter=formatter,
)


async def example_msghub() -> None:
    async with MsgHub(
        [alice, bob, charlie],
        announcement=Msg("system", "现在大家互相认识一下，简单的自我介绍。", "system"),
    ):
        await alice()
        await bob()
        await charlie()

async def example_memory() -> None:
    print("Alice 的记忆：")
    for msg in await alice.memory.get_memory():
        print(f"{msg.name}: {json.dumps(msg.content, indent=4, ensure_ascii=False)}")

asyncio.run(example_msghub())
asyncio.run(example_memory())