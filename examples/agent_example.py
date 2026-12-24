"""Example: a LlamaIndex agent using OilPriceAPIToolSpec.

Requires an OpenAI key (or swap in any LlamaIndex-supported LLM) and an
OilPriceAPI key:

    pip install llama-index-tools-oilpriceapi llama-index-llms-openai
    export OPENAI_API_KEY=sk-...
    export OILPRICEAPI_KEY=...

    python examples/agent_example.py
"""

import os

from llama_index.core.agent import ReActAgent
from llama_index.llms.openai import OpenAI

from llama_index.tools.oilpriceapi import OilPriceAPIToolSpec


def main() -> None:
    tool_spec = OilPriceAPIToolSpec(api_key=os.environ["OILPRICEAPI_KEY"])

    agent = ReActAgent.from_tools(
        tool_spec.to_tool_list(),
        llm=OpenAI(model="gpt-4o-mini"),
        verbose=True,
    )

    print(agent.chat("What is the current price of Brent crude, and how does "
                     "it compare to WTI?"))


if __name__ == "__main__":
    main()
