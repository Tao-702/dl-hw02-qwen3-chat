# 深度学习第二次上机作业 · 本地纯文本聊天

本次作业使用 Streamlit 搭建聊天界面，通过本机 Ollama 调用 Qwen3 进行多轮文本对话。回答会逐步显示，侧边栏可切换模型、调整上下文长度和单次生成上限。

## 运行步骤

在本机安装 Python 和 Ollama，启动 Ollama 服务。打开本目录下的 PowerShell，激活所用的 Python 环境。首次运行时，安装依赖并下载模型。

```powershell
python -m pip install -r requirements.txt
ollama pull qwen3:1.7b
```

运行启动脚本。

```powershell
.\run_chat.ps1
```

也可以直接运行主程序。

```powershell
python -m streamlit run app.py --server.address 127.0.0.1 --server.port 8501
```

## 使用方法

打开 [本地聊天页面](http://127.0.0.1:8501)，在侧边栏选择 `qwen3:1.7b`，输入问题并按回车发送。可继续追问，程序会将最近 12 条消息作为对话上下文发送给模型。

聊天记录仅保存在当前网页会话中，可在侧边栏导出 JSON 文件。
