# 三套 Agent 系统 - 快速启动指南

## 环境准备

```bash
pip install openai>=1.0.0 python-dotenv>=1.0.0
```

设置环境变量：
```bash
export OPENAI_API_KEY=sk-your-key-here
export OPENAI_BASE_URL=https://api.openai.com/v1  # 可选，默认 OpenAI
```

## 系统A：内容运营自动化系统

```bash
cd content_ops_system
python main.py
```

## 系统B：代码评审与重构系统

```bash
cd code_review_system
python main.py
```

## 系统C：智能客服系统

```bash
cd smart客服_system
python main.py
```

## 架构总览

```
System A                    System B                    System C
┌──────────────┐          ┌──────────────┐          ┌──────────────┐
│  选题Agent    │          │  扫描Agent    │          │  意图Agent    │
│  (热点+TF-IDF)│          │  (代码规范)   │          │  (长链推理)   │
└──────┬───────┘          └──────┬───────┘          └──────┬───────┘
       │                         │                         │
       ▼                         ▼                         ▼
┌──────────────┐          ┌──────────────┐          ┌──────────────┐
│  创作Agent   │          │  重构Agent    │          │  RAG检索Agent │
│  (多平台适配) │          │  (长链推理)   │          │  (知识库匹配) │
└──────┬───────┘          └──────┬───────┘          └──────┬───────┘
       │                         │                         │
       ▼                         ▼                         ▼
┌──────────────┐          ┌──────────────┐          ┌──────────────┐
│  审核Agent   │          │  测试Agent   │          │  回复Agent    │
│  (三维度检测) │          │  (置信度闭环) │          │  (置信度分级) │
└──────┬───────┘          └──────┬───────┘          └──────┬───────┘
       │                         │                         │
       └── 修订循环 ←────────────┘                         │
              (最多3轮)                              转人工分级
```
