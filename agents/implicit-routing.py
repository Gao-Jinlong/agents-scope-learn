import asyncio
import os

from agentscope.agent import ReActAgent
from agentscope.formatter import DashScopeChatFormatter
from agentscope.memory import InMemoryMemory
from agentscope.message import Msg
from agentscope.model import DashScopeChatModel
from agentscope.tool import ToolResponse, Toolkit


async def generate_python(demand: str) -> ToolResponse:
    """根据需求生成 Python 代码

    Args:
        demand (str): 对 Python 代码的需求描述
    """
    python_agent = ReActAgent(
        name="PythonAgent",
        sys_prompt="你是一个 Python 专家，你的目标是根据需求生成 Python 代码。",
        model=DashScopeChatModel(
            model_name="qwen-plus",
            api_key=os.environ["DASHSCOPE_API_KEY"],
            stream=False,
        ),
        memory=InMemoryMemory(),
        formatter=DashScopeChatFormatter(),
        toolkit=Toolkit(),
    )

    msg_res = await python_agent(Msg("user", demand, "user"))

    return ToolResponse(content=list(msg_res.get_content_blocks("text")))


async def generate_poem(demand: str) -> ToolResponse:
    """根据需求生成诗歌

    Args:
        demand (str): 对诗歌的需求描述
    """
    pass


async def web_search(demand: str) -> ToolResponse:
    """根据需求进行网络搜索

    Args:
        demand (str): 对搜索的需求描述
    """
    pass


toolkit = Toolkit()
toolkit.register_tool_function(generate_python)
toolkit.register_tool_function(generate_poem)


router_implicit = ReActAgent(
    name="Router",
    sys_prompt="你是一个路由智能体。你的目标是将用户查询路由到正确的后续任务。",
    model=DashScopeChatModel(
        model_name="qwen-max",
        api_key=os.environ["DASHSCOPE_API_KEY"],
        stream=False,
    ),
    formatter=DashScopeChatFormatter(),
    toolkit=toolkit,
    memory=InMemoryMemory(),
)


async def example_router_implicit() -> None:
    msg_user = Msg(
        "user",
        "帮我在 Python 中生成一个快速排序函数",
        "user",
    )

    await router_implicit(msg_user)


asyncio.run(example_router_implicit())
