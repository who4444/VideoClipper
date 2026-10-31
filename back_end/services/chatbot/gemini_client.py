import os
import logging
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

logger = logging.getLogger(__name__)

_client = None


def _get_client():
    global _client
    if _client is None:
        api_key = os.getenv("DEEPSEEK_API_KEY")
        base_url = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
        if not api_key:
            raise RuntimeError("DEEPSEEK_API_KEY not set")
        logger.info(f"Initializing DeepSeek client: {base_url}")
        _client = OpenAI(api_key=api_key, base_url=base_url)
    return _client


def build_messages(sys_prompt, context, query, conversation_history=None):
    sections = []
    if conversation_history:
        sections.append(f"### Conversation History:\n{conversation_history}")
    sections.append(
        "Using only the following context information, answer the user's query.\n"
        "If the answer is not in the context, say \"I don't know\".\n\n"
        f"### Context:\n{context}\n\n"
        f"### User Query:\n{query}\n\n"
        "### Answer:"
    )
    return [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": "\n\n".join(sections)},
    ]


def generate_response(sys_prompt, context, query, conversation_history=None):
    model = os.getenv("DEEPSEEK_MODEL", "deepseek-v4-flash")
    client = _get_client()
    logger.info(f"Generating response with DeepSeek model: {model}")
    response = client.chat.completions.create(
        model=model,
        messages=build_messages(
            sys_prompt=sys_prompt,
            context=context,
            query=query,
            conversation_history=conversation_history,
        ),
        timeout=120,
    )
    return response.choices[0].message.content or ""
