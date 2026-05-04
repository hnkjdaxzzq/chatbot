# 🤖 LangChain 多轮对话机器人

一个基于 LangChain 的命令行多轮对话机器人，支持记忆、历史裁剪和流式输出。

## ✨ 功能特性

- **🧠 多轮对话记忆**：使用 `RunnableWithMessageHistory` 实现上下文感知的多轮对话
- **✂️ 自动历史裁剪**：使用 `trim_messages` 智能裁剪历史，避免上下文过长
- **💾 历史持久化**：使用自定义 `FileChatMessageHistory` 将对话历史保存到本地 JSON 文件
- **⚡ 流式输出**：实时显示 AI 回复，提升用户体验
- **💭 思考提示**：在等待 LLM 响应时显示动态提示语，缓解用户等待焦虑
- **🔧 简单配置**：支持环境变量配置 API Key 和自定义 API 地址

## 📋 环境要求

- Python >= 3.11
- OpenAI API Key（或其他兼容 OpenAI 格式的 API）

## 🚀 快速开始

### 1. 克隆仓库

```bash
git clone https://github.com/<your-username>/chatbot.git
cd chatbot
```

### 2. 安装依赖

使用 [uv](https://github.com/astral-sh/uv) 安装依赖：

```bash
# 安装 uv（如果尚未安装）
curl -LsSf https://astral.sh/uv/install.sh | sh

# 创建虚拟环境并安装依赖
uv sync
```

或者使用 pip：

```bash
pip install langchain langchain-openai
```

### 3. 配置 API Key

**方式一：.env 文件（推荐）**

```bash
# 复制示例文件
cp .env.example .env

# 编辑 .env 文件，填入你的 API Key
```

`.env` 文件内容示例：

```env
OPENAI_API_KEY=sk-your-api-key-here
OPENAI_BASE_URL=https://api.openai.com/v1  # 可选
```

**方式二：环境变量**

```bash
# Linux/macOS
export OPENAI_API_KEY="your-api-key-here"

# Windows PowerShell
$env:OPENAI_API_KEY="your-api-key-here"
```

**方式三：运行时输入**

如果未配置环境变量或 .env 文件，程序启动时会提示输入 API Key。

**可选：自定义 API 地址**

如果使用其他兼容 OpenAI 格式的 API（如 Azure、第三方代理等）：

```bash
export OPENAI_BASE_URL="https://your-custom-api-endpoint.com/v1"
```

### 4. 运行程序

```bash
uv run python main.py
```

或：

```bash
python main.py
```

## 📝 使用说明

### 基本对话

启动程序后，直接输入文本即可开始对话。在等待 AI 响应时，你会看到动态的思考提示：

```
👤 你: 你好！
🤖 AI: 📝 正在组织语言...
🤖 AI: 你好！很高兴见到你。有什么我可以帮助你的吗？

👤 你: 我叫小明
🤖 AI: 💭 让我想想...
🤖 AI: 你好小明！很高兴认识你。

👤 你: 还记得我的名字吗？
🤖 AI: ✨ 正在生成回复...
🤖 AI: 当然记得，你叫小明！
```

思考提示会在 AI 开始回复时自动消失，然后显示流式回复内容。

### 内置命令

| 命令 | 说明 |
|------|------|
| `/clear` | 清空当前会话历史 |
| `/history` | 查看当前会话历史记录 |
| `/exit` 或 `/quit` | 退出程序 |

### 历史记录文件

对话历史会自动保存到 `chat_history.json` 文件中：

```json
{
  "default_session": [
    {"type": "human", "content": "你好！"},
    {"type": "ai", "content": "你好！很高兴见到你。"}
  ]
}
```

你可以删除此文件来清空所有历史记录。

## 🏗️ 项目结构

```
chatbot/
├── main.py           # 主程序
├── pyproject.toml    # 项目配置和依赖
├── README.md         # 项目说明
└── chat_history.json # 历史记录文件（运行时生成）
```

## 🔍 核心实现解析

### 1. 文件历史存储 (`FileChatMessageHistory`)

自定义的 `BaseChatMessageHistory` 实现，将消息序列化为 JSON 格式并持久化到文件：

```python
class FileChatMessageHistory(BaseChatMessageHistory):
    def __init__(self, session_id: str, file_path: Path):
        # 加载已有历史
        self._load()
    
    def add_message(self, message: BaseMessage):
        # 添加消息并自动保存
        self._messages.append(message)
        self._save()
```

### 2. 自动历史裁剪 (`trim_messages`)

使用 LangChain 的 `trim_messages` 工具智能裁剪历史：

```python
trimmed = trim_messages(
    history.messages,
    max_tokens=MAX_HISTORY_MESSAGES,
    strategy="last",
    include_system=True,
)
```

### 3. 带记忆的对话链 (`RunnableWithMessageHistory`)

将基础链包装为带历史记忆的链：

```python
chain_with_history = RunnableWithMessageHistory(
    chain,
    get_session_history,
    input_messages_key="input",
    history_messages_key="history",
)
```

### 4. 流式输出

使用 LangChain 的 `stream` 方法实现实时输出：

```python
for chunk in chain.stream(
    {"input": user_input},
    config={"configurable": {"session_id": session_id}},
):
    print(chunk.content, end="", flush=True)
```

### 5. 思考提示 (ThinkingIndicator)

在等待 LLM 响应时显示动态提示语，缓解用户等待焦虑：

```python
thinking = ThinkingIndicator(interval=0.8)
thinking.start()  # 启动思考提示

for chunk in chain.stream(...):
    if not thinking_started and content:
        thinking.stop(clear=True)  # 收到内容后停止提示
        print("🤖 AI: ", end="", flush=True)
    # 输出内容...
```

提示语会循环显示，收到 AI 回复后自动清除并显示实际内容。

## ⚙️ 自定义配置

你可以通过修改 `main.py` 中的配置常量来自定义行为：

```python
# 历史记录存储文件路径
HISTORY_FILE = Path("chat_history.json")

# 最大保留的历史消息数量
MAX_HISTORY_MESSAGES = 10

# 系统提示词
SYSTEM_PROMPT = "你是一个友好、 helpful 的 AI 助手..."

# LLM 模型
llm = ChatOpenAI(model="gpt-3.5-turbo", streaming=True)
```

## 🤝 贡献

欢迎提交 Issue 和 Pull Request！

## 📄 许可证

MIT License
