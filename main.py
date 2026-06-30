from dataclasses import dataclass, field

from pydantic_ai import Agent, ApprovalRequired
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.openai import OpenAIProvider
from pydantic_ai_backends import ConsoleCapability, StateBackend


def print_content(input: list[str]):
    for line in input:
        print(line)


def main():
    model = OpenAIChatModel(
        model_name="qwen-35",
        provider=OpenAIProvider(base_url="http://0.0.0.0:8000/v1", api_key="fkyou"),
    )

    @dataclass
    class Deps:
        backend: StateBackend

    console_cap = ConsoleCapability()

    agent = Agent(
        model=model,
        system_prompt="""You are a project assistant.

        File organization:
        - /project/ - Persistent project files (in memory only)
        - /workspace/ - Working files (in memory only)
        - /temp/ or /scratch/ - Temporary files (in memory only)

        Use the appropriate location based on whether files should persist.
        """,
        capabilities=[console_cap],
    )
    backend = StateBackend()
    result = agent.run_sync(
        user_prompt="""Create a small Python project:
        1. Create /project/src/app.py with a simple Flask app
        2. Create /project/requirements.txt with dependencies
        3. Create /scratch/notes.txt with implementation notes (temporary)
        4. Create /project/README.md with project description
        """,
        deps=Deps(
            backend=backend,
        ),
    )
    from pprint import pprint

    for filename, content in backend.files.items():
        print(f"filename: {filename}")
        print(print_content(content["content"]))
        print()

    pprint(result.output)
    pprint(result)


if __name__ == "__main__":
    main()
