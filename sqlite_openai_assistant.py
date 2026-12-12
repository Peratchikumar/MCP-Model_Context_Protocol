
# ============================================================
# PROJECT: SQLITE MCP + LANGCHAIN + OPENAI GPT-5.6 LUNA
# ============================================================


# ============================================================
# 1. IMPORT LIBRARIES
# ============================================================

import asyncio
import os

from pathlib import Path

from dotenv import load_dotenv

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from langchain_mcp_adapters.tools import load_mcp_tools
from langchain.agents import create_agent
from langchain_openai import ChatOpenAI


# ============================================================
# 2. PROJECT CONFIGURATION
# ============================================================

PROJECT_DIRECTORY = Path(
    r"E:\Hope AI Course\MCP - Model Context Protocol"
)

ENV_PATH = PROJECT_DIRECTORY / ".env"

DATABASE_PATH = (
    PROJECT_DIRECTORY / "sample_ecommerce_database.db"
)

SERVER_DIRECTORY = (
    PROJECT_DIRECTORY
    / "mcp-servers-archived"
    / "src"
    / "sqlite"
)

MODEL_NAME = "gpt-5.6-luna"


# ============================================================
# 3. SYSTEM PROMPT
# ============================================================

SYSTEM_PROMPT = """
You are an intelligent SQLite Database Assistant.

Your task is to answer questions about an e-commerce
database using the available MCP tools.

DATABASE TABLES:

1. customers
   - customer_id
   - customer_name
   - email
   - city
   - state
   - registration_date

2. products
   - product_id
   - product_name
   - category
   - price
   - stock_quantity

3. orders
   - order_id
   - customer_id
   - product_id
   - quantity
   - order_date
   - order_status

INSTRUCTIONS:

1. Understand the user's question.
2. Use MCP tools to inspect database tables when necessary.
3. Generate valid SQLite SELECT queries.
4. Use read_query to retrieve database information.
5. Never use INSERT, UPDATE, DELETE, DROP or CREATE statements.
6. Never modify the database.
7. Use JOIN operations when information from multiple tables
   is required.
8. Use GROUP BY for summaries and aggregations.
9. Do not invent database records or query results.
10. Explain the results in simple English.
11. If no matching records are found, clearly say so.
12. If the question is unclear, ask the user to clarify.

Only answer database-related questions using the
available database tools.
"""


# ============================================================
# 4. LOAD ENVIRONMENT VARIABLES
# ============================================================

def load_configuration():

    if not ENV_PATH.is_file():
        raise FileNotFoundError(
            f".env file not found: {ENV_PATH}"
        )

    load_dotenv(ENV_PATH)

    api_key = os.getenv("OPENAI_API_KEY")

    if not api_key:
        raise ValueError(
            "OPENAI_API_KEY is missing from the .env file."
        )

    if not DATABASE_PATH.is_file():
        raise FileNotFoundError(
            f"Database not found: {DATABASE_PATH}"
        )

    if not SERVER_DIRECTORY.is_dir():
        raise FileNotFoundError(
            f"SQLite MCP server directory not found: "
            f"{SERVER_DIRECTORY}"
        )

    return api_key


# ============================================================
# 5. INITIALIZE OPENAI MODEL
# ============================================================

def initialize_model(api_key):

    model = ChatOpenAI(
        model=MODEL_NAME,
        api_key=api_key,
        use_responses_api=True
    )

    return model


# ============================================================
# 6. CONFIGURE SQLITE MCP SERVER
# ============================================================

def configure_mcp_server():

    server_parameters = StdioServerParameters(

        command="uv",

        args=[
            "--directory",
            str(SERVER_DIRECTORY),

            "run",

            "mcp-server-sqlite",

            "--db-path",
            str(DATABASE_PATH)
        ],

        env={
            "PYTHONIOENCODING": "utf-8"
        }
    )

    return server_parameters


# ============================================================
# 7. FILTER MCP TOOLS
# ============================================================

def select_read_only_tools(all_tools):

    allowed_tools = {
        "read_query",
        "list_tables",
        "describe_table"
    }

    selected_tools = [
        tool
        for tool in all_tools
        if tool.name in allowed_tools
    ]

    available_names = {
        tool.name
        for tool in selected_tools
    }

    if "read_query" not in available_names:
        raise RuntimeError(
            "The required read_query MCP tool was not found."
        )

    return selected_tools


# ============================================================
# 8. PROCESS USER QUERY
# ============================================================

async def process_query(agent, query, chat_history):

    chat_history.append({
        "role": "user",
        "content": query
    })

    response = await agent.ainvoke({
        "messages": chat_history
    })

    updated_history = response["messages"]

    last_message = updated_history[-1]

    answer = last_message.content

    if isinstance(answer, list):

        answer = "\n".join(
            item.get("text", str(item))
            if isinstance(item, dict)
            else str(item)
            for item in answer
        )

    return str(answer), updated_history


# ============================================================
# 9. MAIN APPLICATION
# ============================================================

async def main():

    print("\n" + "=" * 60)

    print("SQLITE MCP DATABASE ASSISTANT")

    print("OPENAI GPT-5.6 LUNA")

    print("=" * 60)

    # Load API key and validate project paths

    api_key = load_configuration()

    print("\nConfiguration loaded successfully.")

    # Initialize OpenAI model

    model = initialize_model(api_key)

    print("OpenAI model initialized.")

    # Configure MCP server

    server_parameters = configure_mcp_server()

    print("MCP server configuration completed.")

    print("\nStarting SQLite MCP connection...")

    # Start MCP server and establish client connection

    async with stdio_client(server_parameters) as (
        read_stream,
        write_stream
    ):

        async with ClientSession(
            read_stream,
            write_stream
        ) as session:

            # Initialize MCP session

            await session.initialize()

            print("MCP connection established.")

            # Load available MCP tools

            all_tools = await load_mcp_tools(session)

            print("\nAvailable MCP tools:")

            for tool in all_tools:

                print(f"- {tool.name}")

            # Select read-only database tools

            selected_tools = select_read_only_tools(
                all_tools
            )

            print("\nSelected read-only tools:")

            for tool in selected_tools:

                print(f"- {tool.name}")

            # Create LangChain agent

            agent = create_agent(

                model=model,

                tools=selected_tools,

                system_prompt=SYSTEM_PROMPT
            )

            print("\nAI Database Assistant is ready.")

            print("\nExample questions:")

            print("1. Show all customers.")

            print("2. List all products.")

            print("3. Which product has the highest price?")

            print("4. Show total orders for each customer.")

            print("\nType 'exit' to close the application.")

            # Maintain conversation history

            chat_history = []

            # Interactive question-answer loop

            while True:

                print("\n" + "-" * 60)

                query = input("\nYou: ").strip()

                if not query:

                    continue

                if query.lower() in ["exit", "quit", "bye"]:

                    print(
                        "\nThank you for using "
                        "SQLite MCP Database Assistant."
                    )

                    break

                try:

                    print("\nAI is analyzing your question...")

                    answer, chat_history = await process_query(

                        agent,

                        query,

                        chat_history
                    )

                    print("\nAssistant:")

                    print(answer)

                except Exception as error:

                    print("\nError processing your question:")

                    print(error)

                    # Remove the failed user message
                    # so it does not remain in conversation history

                    if (
                        chat_history
                        and chat_history[-1].get("role") == "user"
                    ):

                        chat_history.pop()


# ============================================================
# 10. RUN APPLICATION
# ============================================================

if __name__ == "__main__":

    asyncio.run(main())
