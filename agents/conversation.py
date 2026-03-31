import asyncio
import os

from agentscope.agent import ReActAgent, UserAgent
from agentscope.formatter import DashScopeChatFormatter
from agentscope.memory import InMemoryMemory
from agentscope.model import DashScopeChatModel
from agentscope.tool import Toolkit


friday = ReActAgent(
    name="Friday",
    sys_prompt="你是一个名为 Friday 的人工智能助手",
    model=DashScopeChatModel(
        model_name="glm-5", api_key=os.environ["DASHSCOPE_API_KEY"]
    ),
    formatter=DashScopeChatFormatter(),
    memory=InMemoryMemory(),
    toolkit=Toolkit(),
)

user = UserAgent(name="User")


async def run_conversation() -> None:
    """模拟用户与 Friday 之间的对话"""
    msg = None
    while True:
        msg = await friday(msg)
        msg = await user(msg)
        if msg.get_text_content() == "exit":
            break

asyncio.run(run_conversation())