#!/usr/bin/env python3
"""
LangChain 命令行多轮对话机器人

功能特性：
- 多轮对话 + 记忆（RunnableWithMessageHistory）
- 自动裁剪历史（trim_messages）
- 历史持久化到本地文件
- 流式输出（stream）
- 支持 .env 文件配置
"""

import os
import sys

# 加载 .env 文件中的环境变量
from dotenv import load_dotenv
load_dotenv()
import json
import atexit
import time
import threading
from pathlib import Path
from typing import Optional
from getpass import getpass

from langchain_core.chat_history import BaseChatMessageHistory
from langchain_core.messages import (
    BaseMessage,
    SystemMessage,
    HumanMessage,
    AIMessage,
    trim_messages,
)
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_openai import ChatOpenAI


# ============ 配置 ============
# 历史记录存储文件路径
HISTORY_FILE = Path("chat_history.json")
# 最大保留的历史消息数量（用于裁剪）
MAX_HISTORY_MESSAGES = 10
# 系统提示词
SYSTEM_PROMPT = "你是一个友好、 helpful 的 AI 助手，能够进行多轮对话。"


class ThinkingIndicator:
    """
    思考指示器
    在 LLM 接口返回消息前显示等待提示，缓解用户等待焦虑
    """

    # 等待提示语列表
    WAITING_MESSAGES = [
        "🤔 正在思考中",
        "📝 正在组织语言",
        "💭 让我想想",
        "🔍 正在查找相关信息",
        "✨ 正在生成回复",
        "⏳ 稍等一下",
        "🧠 正在处理你的问题",
    ]

    def __init__(self, interval: float = 0.5):
        self.interval = interval
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._message_index = 0

    def _animate(self) -> None:
        """动画循环"""
        # 显示初始提示
        message = self.WAITING_MESSAGES[0]
        sys.stdout.write(f"\r🤖 AI: {message}...")
        sys.stdout.flush()

        while not self._stop_event.is_set():
            # 等待一段时间
            if self._stop_event.wait(self.interval):
                break

            # 切换到下一个提示语
            self._message_index = (self._message_index + 1) % len(self.WAITING_MESSAGES)
            message = self.WAITING_MESSAGES[self._message_index]
            sys.stdout.write(f"\r🤖 AI: {message}...   ")
            sys.stdout.flush()

    def start(self) -> None:
        """开始显示等待提示"""
        self._stop_event.clear()
        self._message_index = 0
        self._thread = threading.Thread(target=self._animate, daemon=True)
        self._thread.start()

    def stop(self, clear: bool = True) -> None:
        """停止显示等待提示"""
        self._stop_event.set()
        if self._thread:
            self._thread.join(timeout=0.1)
        if clear:
            # 清除等待提示
            sys.stdout.write("\r" + " " * 50 + "\r")
            sys.stdout.flush()

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.stop()
        return False


class FileChatMessageHistory(BaseChatMessageHistory):
    """
    基于文件的聊天历史存储
    实现消息持久化到本地 JSON 文件
    """

    def __init__(self, session_id: str, file_path: Path = HISTORY_FILE):
        self.session_id = session_id
        self.file_path = file_path
        self._messages: list[BaseMessage] = []
        self._load()

    def _load(self) -> None:
        """从文件加载历史记录"""
        if self.file_path.exists():
            try:
                with open(self.file_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    session_data = data.get(self.session_id, [])
                    self._messages = self._deserialize_messages(session_data)
            except (json.JSONDecodeError, KeyError) as e:
                print(f"⚠️  加载历史记录失败: {e}")
                self._messages = []

    def _save(self) -> None:
        """保存历史记录到文件"""
        data = {}
        if self.file_path.exists():
            try:
                with open(self.file_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
            except json.JSONDecodeError:
                data = {}

        data[self.session_id] = self._serialize_messages(self._messages)

        with open(self.file_path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    def _serialize_messages(self, messages: list[BaseMessage]) -> list[dict]:
        """将消息序列化为字典列表"""
        result = []
        for msg in messages:
            msg_type = "human" if isinstance(msg, HumanMessage) else \
                      "ai" if isinstance(msg, AIMessage) else "system"
            result.append({
                "type": msg_type,
                "content": msg.content,
            })
        return result

    def _deserialize_messages(self, data: list[dict]) -> list[BaseMessage]:
        """将字典列表反序列化为消息对象"""
        result = []
        for item in data:
            msg_type = item.get("type")
            content = item.get("content", "")
            if msg_type == "human":
                result.append(HumanMessage(content=content))
            elif msg_type == "ai":
                result.append(AIMessage(content=content))
            elif msg_type == "system":
                result.append(SystemMessage(content=content))
        return result

    @property
    def messages(self) -> list[BaseMessage]:
        """获取所有消息"""
        return self._messages

    def add_message(self, message: BaseMessage) -> None:
        """添加单条消息"""
        self._messages.append(message)
        self._save()

    def clear(self) -> None:
        """清空历史记录"""
        self._messages = []
        self._save()


# 全局历史存储管理器
_history_store: dict[str, FileChatMessageHistory] = {}


def get_session_history(session_id: str) -> BaseChatMessageHistory:
    """
    获取或创建会话历史记录
    用于 RunnableWithMessageHistory
    """
    if session_id not in _history_store:
        _history_store[session_id] = FileChatMessageHistory(session_id)
    return _history_store[session_id]


def create_chat_chain() -> RunnableWithMessageHistory:
    """
    创建带记忆的聊天链
    包含：系统提示、历史占位符、用户输入、自动裁剪
    """
    # 获取 API Key
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        print("🔑 请输入你的 OpenAI API Key（输入不会显示）:")
        api_key = getpass("")
        os.environ["OPENAI_API_KEY"] = api_key

    # 可选：配置自定义 Base URL（用于兼容其他 OpenAI 格式 API）
    base_url = os.environ.get("OPENAI_BASE_URL")

    # 创建 LLM
    llm_kwargs = {"model": os.environ.get("OPENAI_MODEL", "gpt-3.5-turbo")}
    if base_url:
        llm_kwargs["base_url"] = base_url

    llm = ChatOpenAI(**llm_kwargs, streaming=True)

    # 创建提示词模板
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", SYSTEM_PROMPT),
            MessagesPlaceholder(variable_name="history"),
            ("human", "{input}"),
        ]
    )

    # 创建基础链
    chain = prompt | llm

    # 包装为带历史的链
    chain_with_history = RunnableWithMessageHistory(
        chain,
        get_session_history,
        input_messages_key="input",
        history_messages_key="history",
    )

    return chain_with_history


def trim_session_history(session_id: str, max_messages: int = MAX_HISTORY_MESSAGES) -> None:
    """
    裁剪会话历史，保留最近的 max_messages 条消息
    """
    history = get_session_history(session_id)
    
    if len(history.messages) <= max_messages:
        return

    # 使用 trim_messages 进行智能裁剪
    # 策略：保留系统消息 + 最近的用户/AI消息
    trimmed = trim_messages(
        history.messages,
        max_tokens=max_messages,
        token_counter=len,  # 简单计数方式
        strategy="last",
        include_system=True,
        allow_partial=False,
        start_on="human",
    )
    
    # 更新历史
    history.clear()
    for msg in trimmed:
        history.add_message(msg)


def print_welcome() -> None:
    """打印欢迎信息"""
    print("=" * 50)
    print("🤖 LangChain 多轮对话机器人")
    print("=" * 50)
    print("\n功能特性：")
    print("  • 多轮对话记忆")
    print("  • 自动历史裁剪")
    print("  • 本地文件持久化")
    print("  • 流式输出")
    print("  • 思考提示动画")
    print("\n命令：")
    print("  /clear - 清空当前会话历史")
    print("  /history - 查看当前会话历史")
    print("  /exit 或 /quit - 退出程序")
    print("=" * 50)
    print()


def handle_command(command: str, session_id: str) -> bool:
    """
    处理特殊命令
    返回 True 表示命令已处理，False 表示需要正常对话
    """
    cmd = command.strip().lower()

    if cmd == "/clear":
        history = get_session_history(session_id)
        history.clear()
        print("✅ 会话历史已清空")
        return True

    elif cmd == "/history":
        history = get_session_history(session_id)
        messages = history.messages
        if not messages:
            print("📭 当前会话没有历史记录")
        else:
            print(f"\n📜 当前会话历史（共 {len(messages)} 条）：")
            print("-" * 40)
            for i, msg in enumerate(messages, 1):
                role = "🤖 AI" if isinstance(msg, AIMessage) else \
                       "👤 你" if isinstance(msg, HumanMessage) else "⚙️  系统"
                content = msg.content[:100] + "..." if len(msg.content) > 100 else msg.content
                print(f"{i}. {role}: {content}")
            print("-" * 40)
        return True

    elif cmd in ["/exit", "/quit"]:
        print("👋 再见！")
        return True

    return False


def chat_loop() -> None:
    """
    主聊天循环
    """
    session_id = "default_session"
    
    print_welcome()

    # 创建聊天链
    try:
        chain = create_chat_chain()
    except Exception as e:
        print(f"❌ 初始化失败: {e}")
        return

    print("💬 开始对话吧！\n")

    while True:
        try:
            # 获取用户输入
            user_input = input("👤 你: ").strip()

            if not user_input:
                continue

            # 处理命令
            if user_input.startswith("/"):
                if user_input.lower() in ["/exit", "/quit"]:
                    break
                if handle_command(user_input, session_id):
                    continue

            # 先裁剪历史（保持上下文在合理范围）
            trim_session_history(session_id, MAX_HISTORY_MESSAGES)

            # 流式输出 AI 回复
            full_response = ""
            thinking = ThinkingIndicator(interval=0.8)
            thinking_started = False

            try:
                # 启动思考指示器
                thinking.start()

                for chunk in chain.stream(
                    {"input": user_input},
                    config={"configurable": {"session_id": session_id}},
                ):
                    content = chunk.content if hasattr(chunk, "content") else str(chunk)

                    # 第一次收到内容时，停止等待提示并开始输出
                    if not thinking_started and content:
                        thinking.stop(clear=True)
                        print("🤖 AI: ", end="", flush=True)
                        thinking_started = True

                    if thinking_started:
                        print(content, end="", flush=True)
                    full_response += content

                # 如果一直没收到内容（异常情况）
                if not thinking_started:
                    thinking.stop(clear=True)
                    print("🤖 AI: ", end="", flush=True)

                print()  # 换行

            except Exception as e:
                thinking.stop(clear=True)
                print(f"\n❌ 生成回复时出错: {e}")
                continue

        except KeyboardInterrupt:
            print("\n\n👋 再见！")
            break
        except EOFError:
            print("\n👋 再见！")
            break


def cleanup() -> None:
    """程序退出时的清理工作"""
    # 历史记录已通过 FileChatMessageHistory 自动保存
    pass


def main():
    """程序入口"""
    atexit.register(cleanup)
    chat_loop()


if __name__ == "__main__":
    main()
