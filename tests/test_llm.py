
from langchain_core.messages import HumanMessage
from app.agent.graph import get_llm
from app.configs import get_settings


def main():
    settings = get_settings()

    print("\n========== CONFIG ==========")
    print("Provider:", settings.llm_provider)
    print("Model:", settings.llm_model)
    print("Base URL:", settings.llm_base_url)
    print("Max tokens:", settings.llm_max_output_tokens)

    llm = get_llm()

    response = llm.invoke([
        HumanMessage(content="Reply with exactly: Hello")
    ])

    print("\n========== RESPONSE ==========")
    print("Content:", repr(response.content))
    print("Additional kwargs:", response.additional_kwargs)
    print("Response metadata:", response.response_metadata)
    print("Usage metadata:", response.usage_metadata)
    print("Tool calls:", response.tool_calls)
    print("================================")


if __name__ == "__main__":
    main()
