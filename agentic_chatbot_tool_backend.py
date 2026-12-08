from langgraph.graph import StateGraph, START, END
from typing import TypedDict, Annotated
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph.message import add_messages
import sqlite3
from langgraph.prebuilt import ToolNode, tools_condition
from langchain_tavily import TavilySearch
from langchain_core.tools import tool
import ast
import math
import operator
import requests
import os
from typing import Any



load_dotenv()


# LLM
llm = ChatGoogleGenerativeAI(
    model=os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite"),
    temperature=0.7
)



# Tools

if os.getenv("TAVILY_API_KEY"):
    search_tool = TavilySearch(
        max_results=5,
        topic="general",
        search_depth=os.getenv("TAVILY_SEARCH_DEPTH", "basic"),
    )
else:
    @tool("tavily_search")
    def search_tool(query: str) -> str:
        """
        Search the web for current events, recent information,
        or general internet queries using Tavily.
        """
        return (
            "Tavily API key is missing. "
            "Set the TAVILY_API_KEY environment variable."
        )


_BINARY_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

_UNARY_OPERATORS = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

_SAFE_FUNCTIONS = {
    "abs": abs,
    "round": round,
    "min": min,
    "max": max,
    "sum": sum,
    "pow": pow,
    "sqrt": math.sqrt,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "log": math.log,
    "log10": math.log10,
    "exp": math.exp,
    "ceil": math.ceil,
    "floor": math.floor,
    "fabs": math.fabs,
}

_SAFE_CONSTANTS = {
    "pi": math.pi,
    "e": math.e,
}


def _eval_ast_node(node: ast.AST) -> Any:
    """Safely evaluate a restricted arithmetic AST node."""
    if isinstance(node, ast.Expression):
        return _eval_ast_node(node.body)

    if isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            return node.value
        raise ValueError("Only numeric constants are allowed.")

    if isinstance(node, ast.Name):
        if node.id in _SAFE_CONSTANTS:
            return _SAFE_CONSTANTS[node.id]
        raise ValueError(f"Identifier '{node.id}' is not allowed.")

    if isinstance(node, (ast.List, ast.Tuple)):
        return [_eval_ast_node(elem) for elem in node.elts]

    if isinstance(node, ast.BinOp):
        op_fn = _BINARY_OPERATORS.get(type(node.op))
        if op_fn is None:
            raise ValueError(f"Unsupported binary operator: {type(node.op).__name__}")
        left = _eval_ast_node(node.left)
        right = _eval_ast_node(node.right)
        if isinstance(node.op, ast.Pow) and isinstance(right, (int, float)) and abs(right) > 1000:
            raise ValueError("Exponent is too large.")
        return op_fn(left, right)

    if isinstance(node, ast.UnaryOp):
        op_fn = _UNARY_OPERATORS.get(type(node.op))
        if op_fn is None:
            raise ValueError(f"Unsupported unary operator: {type(node.op).__name__}")
        return op_fn(_eval_ast_node(node.operand))

    if isinstance(node, ast.Call):
        if node.keywords:
            raise ValueError("Keyword arguments are not allowed.")
        for arg in node.args:
            if isinstance(arg, ast.Starred):
                raise ValueError("Starred arguments are not allowed.")

        if isinstance(node.func, ast.Name):
            func_name = node.func.id
        elif (
            isinstance(node.func, ast.Attribute)
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == "math"
        ):
            func_name = node.func.attr
        else:
            raise ValueError("Unsupported function call.")

        func = _SAFE_FUNCTIONS.get(func_name)
        if func is None:
            raise ValueError(f"Function '{func_name}' is not allowed.")

        args = [_eval_ast_node(arg) for arg in node.args]
        return func(*args)

    raise ValueError(f"Unsupported syntax element: {type(node).__name__}")


@tool
def calculator(expression: str) -> str:
    """
    Safely evaluate arithmetic and basic math expressions using an AST parser.
    Supports +, -, *, /, //, %, **, parentheses, sqrt, math.sqrt, pi, e, abs, round, min, max, sum.
    Example: (2 + 3) * 4, 2 ** 8, sqrt(16), math.sqrt(144)
    """
    try:
        parsed = ast.parse(expression.strip(), mode="eval")
        result = _eval_ast_node(parsed)
        return str(result)
    except Exception as e:
        return f"Calculation error: {str(e)}"




@tool
def get_stock_price(symbol: str) -> dict:
    """
    Fetch latest stock price for a given symbol (e.g. 'AAPL', 'TSLA')
    using the official Alpha Vantage GLOBAL_QUOTE API.
    """
    ticker_symbol = symbol.strip().upper()
    api_key = os.getenv("ALPHA_VANTAGE_API_KEY")

    if not api_key:
        return {
            "error": (
                "Alpha Vantage API key is missing. "
                "Set the ALPHA_VANTAGE_API_KEY environment variable."
            )
        }

    try:
        url = "https://www.alphavantage.co/query"
        params = {
            "function": "GLOBAL_QUOTE",
            "symbol": ticker_symbol,
            "apikey": api_key,
        }

        response = requests.get(url, params=params, timeout=10)
        response.raise_for_status()
        data = response.json()

        if "Error Message" in data:
            return {"error": data["Error Message"], "symbol": ticker_symbol}
        if "Note" in data:
            return {"error": f"Alpha Vantage rate limit reached: {data['Note']}", "symbol": ticker_symbol}
        if "Information" in data:
            return {"error": f"Alpha Vantage notice: {data['Information']}", "symbol": ticker_symbol}

        quote = data.get("Global Quote") or {}
        if not quote or "05. price" not in quote:
            return {"error": f"No stock data found for symbol '{ticker_symbol}'."}

        price = round(float(quote["05. price"]), 2)
        prev_raw = quote.get("08. previous close")
        previous_close = round(float(prev_raw), 2) if prev_raw not in (None, "") else None
        change_raw = quote.get("09. change")
        change = round(float(change_raw), 2) if change_raw not in (None, "") else None
        pct_raw = quote.get("10. change percent", "")
        change_percent = (
            round(float(str(pct_raw).replace("%", "").strip()), 2)
            if pct_raw not in (None, "")
            else None
        )

        return {
            "symbol": quote.get("01. symbol", ticker_symbol),
            "price": price,
            "previous_close": previous_close,
            "change": change,
            "change_percent": change_percent,
            "latest_trading_day": quote.get("07. latest trading day"),
            "currency": None,  # Not returned by Alpha Vantage GLOBAL_QUOTE endpoint
            "exchange": None,  # Not returned by Alpha Vantage GLOBAL_QUOTE endpoint
            "source": "Alpha Vantage",
        }

    except requests.Timeout:
        return {"error": "The stock price request timed out. Please try again."}
    except requests.HTTPError as error:
        status_code = error.response.status_code if error.response else "unknown"
        return {"error": f"Alpha Vantage API returned an HTTP error: {status_code}"}
    except requests.RequestException as error:
        return {"error": f"Could not connect to Alpha Vantage: {error}"}
    except (KeyError, TypeError, ValueError) as error:
        return {"error": f"Unexpected Alpha Vantage API response: {error}"}



@tool
def get_current_weather(location: str) -> str:
    """
    Get the current real-time weather for a given city or location.

    Args:
        location: City or location name, for example:
                  "Dhaka", "London, UK", or "New York, US".

    Returns:
        A formatted current weather report.
    """

    api_key = os.getenv("OPENWEATHER_API_KEY")

    if not api_key:
        return (
            "Weather API key is missing. "
            "Set the OPENWEATHER_API_KEY environment variable."
        )

    try:
        # Step 1: Convert the location name into latitude and longitude
        geocoding_url = "https://api.openweathermap.org/geo/1.0/direct"

        geocoding_params = {
            "q": location,
            "limit": 1,
            "appid": api_key,
        }

        geo_response = requests.get(
            geocoding_url,
            params=geocoding_params,
            timeout=10,
        )
        geo_response.raise_for_status()

        locations: list[dict[str, Any]] = geo_response.json()

        if not locations:
            return f"Could not find the location: {location}"

        latitude = locations[0]["lat"]
        longitude = locations[0]["lon"]
        resolved_name = locations[0].get("name", location)
        country = locations[0].get("country", "")
        state = locations[0].get("state", "")

        # Step 2: Get current weather using latitude and longitude
        weather_url = "https://api.openweathermap.org/data/2.5/weather"

        weather_params = {
            "lat": latitude,
            "lon": longitude,
            "appid": api_key,
            "units": "metric",
        }

        weather_response = requests.get(
            weather_url,
            params=weather_params,
            timeout=10,
        )
        weather_response.raise_for_status()

        weather_data = weather_response.json()

        temperature = weather_data["main"]["temp"]
        feels_like = weather_data["main"]["feels_like"]
        humidity = weather_data["main"]["humidity"]
        pressure = weather_data["main"]["pressure"]
        description = weather_data["weather"][0]["description"]
        wind_speed = weather_data.get("wind", {}).get("speed", "N/A")
        visibility_meters = weather_data.get("visibility")

        visibility_km = (
            round(visibility_meters / 1000, 1)
            if visibility_meters is not None
            else "N/A"
        )

        location_parts = [resolved_name]

        if state:
            location_parts.append(state)

        if country:
            location_parts.append(country)

        display_location = ", ".join(location_parts)

        return (
            f"Current weather in {display_location}:\n"
            f"- Condition: {description.title()}\n"
            f"- Temperature: {temperature}°C\n"
            f"- Feels like: {feels_like}°C\n"
            f"- Humidity: {humidity}%\n"
            f"- Pressure: {pressure} hPa\n"
            f"- Wind speed: {wind_speed} m/s\n"
            f"- Visibility: {visibility_km} km"
        )

    except requests.Timeout:
        return "The weather service request timed out. Please try again."

    except requests.HTTPError as error:
        status_code = error.response.status_code if error.response else "unknown"

        if status_code == 401:
            return "The OpenWeather API key is invalid or inactive."

        return f"Weather API returned an HTTP error: {status_code}"

    except requests.RequestException as error:
        return f"Could not connect to the weather service: {error}"

    except (KeyError, TypeError, ValueError) as error:
        return f"Unexpected weather API response: {error}"
    


# Make tool list
tools = [search_tool,calculator, get_stock_price,get_current_weather]

# Make the LLM tool-aware
llm_with_tools = llm.bind_tools(tools)




# State
class ChatState(TypedDict):

    messages: Annotated[list[BaseMessage], add_messages]



# Nodes 1
def chat_node(state: ChatState):
    """LLM node that answers directly or invokes the minimal required tool."""
    system_message = SystemMessage(
        content=(
            "You are a helpful Agentic Chatbot with access to tools: "
            "`tavily_search`, `calculator`, `get_stock_price`, and `get_current_weather`.\n\n"
            "Instructions:\n"
            "- Answer general knowledge or conversational questions directly without calling tools.\n"
            "- When web search is required, call `tavily_search` once with a concise, targeted query. "
            "Avoid making multiple or repeated search calls unless the first result is insufficient.\n"
            "- Use `calculator` for math calculations, `get_stock_price` for stock quotes, "
            "and `get_current_weather` for current city weather."
        )
    )
    messages = [system_message, *state['messages']]
    response = llm_with_tools.invoke(messages)
    return {'messages': [response]}

# Nodes 2 - tool node
tool_node = ToolNode(tools)



# Checkpointer
conn = sqlite3.connect(database="chatbot.db", check_same_thread=False)
checkpoint = SqliteSaver(conn)



# graph
graph = StateGraph(ChatState)

# add nodes
graph.add_node('chat_node', chat_node)
graph.add_node('tools', tool_node)

#add edges
graph.add_edge(START, 'chat_node')
graph.add_conditional_edges("chat_node",tools_condition)
graph.add_edge('tools', 'chat_node')

chatbot = graph.compile(checkpointer=checkpoint)



# Helper functions for Streamlit frontend
def get_all_threads():
    all_threads = set()
    for ckpt in checkpoint.list(None):
        all_threads.add(ckpt.config['configurable']['thread_id'])

    return list(all_threads)