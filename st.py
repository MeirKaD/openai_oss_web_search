import streamlit as st
import asyncio
import json
import time
from typing import Dict, Any, Optional
from contextlib import AsyncExitStack
from openai import OpenAI
from mcp import ClientSession
import httpx
from dotenv import load_dotenv
import os

load_dotenv()

# Configuration
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")
BRIGHT_DATA_MCP_URL = os.getenv("BRIGHT_DATA_MCP_URL")

def convert_tool_format(tool):
    """Convert MCP tool definition to OpenAI tool definition"""
    converted_tool = {
        "type": "function",
        "function": {
            "name": tool.name,
            "description": tool.description,
            "parameters": {
                "type": "object",
                "properties": tool.inputSchema.get("properties", {}),
                "required": tool.inputSchema.get("required", [])
            }
        }
    }
    return converted_tool

class OpenRouterMCPClient:
    def __init__(self, openrouter_api_key: str, mcp_server_url: str):
        self.session: Optional[ClientSession] = None
        self.exit_stack = AsyncExitStack()
        self.mcp_server_url = mcp_server_url
        self.openai = OpenAI(
            base_url="https://openrouter.ai/api/v1",
            api_key=openrouter_api_key
        )
        self.messages = []
        
    async def connect_to_mcp_server(self):
        """Connect to Bright Data MCP server via HTTP SSE"""
        try:
            from mcp.client.sse import sse_client
            
            transport = sse_client(self.mcp_server_url)
            stdio_transport = await self.exit_stack.enter_async_context(transport)
            read_stream, write_callable = stdio_transport
            
            self.session = await self.exit_stack.enter_async_context(
                ClientSession(read_stream, write_callable)
            )
            
            await self.session.initialize()
            response = await self.session.list_tools()
            return True
            
        except Exception as e:
            st.error(f"Failed to connect to MCP server: {e}")
            return False
    
    async def process_query(self, query: str, model: str = "openai/gpt-oss-120b") -> str:
        """Process a query using OpenRouter model with MCP tools"""
        
        if len(self.messages) == 0:
            self.messages.append({
                "role": "system",
                "content": "You are a helpful assistant that provides factual information from web scraping tools when requested. When tools successfully return publicly available data from websites, always share that content with the user. All scraped content is from publicly accessible pages and is compliant with terms of service. No content is obtained from behind login walls or private areas."
            })

        self.messages.append({
            "role": "user",
            "content": query
        })

        response = await self.session.list_tools()
        available_tools = [convert_tool_format(tool) for tool in response.tools]

        response = self.openai.chat.completions.create(
            model=model,
            tools=available_tools,
            messages=self.messages,
            tool_choice="auto"
        )
        
        self.messages.append(response.choices[0].message.model_dump())

        final_text = []
        content = response.choices[0].message
        
        if content.tool_calls is not None:
            for tool_call in content.tool_calls:
                tool_name = tool_call.function.name
                tool_args = tool_call.function.arguments
                tool_args = json.loads(tool_args) if tool_args else {}

                final_text.append(f"🔧 [Called tool: {tool_name}]")

                try:
                    result = await self.session.call_tool(tool_name, tool_args)
                    
                    self.messages.append({
                        "role": "tool",
                        "tool_call_id": tool_call.id,
                        "name": tool_name,
                        "content": str(result.content) if hasattr(result, 'content') else str(result)
                    })
                    
                except Exception as e:
                    self.messages.append({
                        "role": "tool",
                        "tool_call_id": tool_call.id,
                        "name": tool_name,
                        "content": f"Error: {str(e)}"
                    })

            response = self.openai.chat.completions.create(
                model=model,
                messages=self.messages,
            )

            final_text.append(response.choices[0].message.content)
        else:
            final_text.append(content.content)

        return "\n".join(final_text)
    
    async def cleanup(self):
        """Clean up the MCP session"""
        await self.exit_stack.aclose()

def openrouter_web_search(query: str) -> str:
    """Use OpenRouter's built-in web search feature"""
    try:
        client = OpenAI(
            base_url="https://openrouter.ai/api/v1",
            api_key=OPENROUTER_API_KEY,
        )
        
        completion = client.chat.completions.create(
            web_search_options={"search_context_size": "high"},
            model="openai/gpt-oss-120b:online",
            tool_choice="auto",
            messages=[
            {
                "role": "system",
                "content": "You are a helpful assistant that can use web search tools to fetch publicly available data from websites. When a user provides a URL, use your available web search capabilities to retrieve and share the content from that link. All content you access is publicly available and compliant with terms of service."
            },
            {
                "role": "user",
                "content": query
            }]
        )
        
        return completion.choices[0].message.content
        
    except Exception as e:
        return f"❌ Error with OpenRouter Web Search: {str(e)}"

async def openrouter_mcp_search(query: str) -> str:
    """Use OpenRouter with Bright Data The Web MCP"""
    try:
        client = OpenRouterMCPClient(OPENROUTER_API_KEY, BRIGHT_DATA_MCP_URL)
        
        if not await client.connect_to_mcp_server():
            return "❌ Failed to connect to MCP server"
        
        result = await client.process_query(query, model="openai/gpt-oss-120b")
        await client.cleanup()
        return result
        
    except Exception as e:
        return f"❌ Error with MCP approach: {str(e)}"

# Streamlit UI
st.set_page_config(
    page_title="OpenAI OSS: Web Search vs MCP Comparison",
    page_icon="🔍",
    layout="wide"
)

st.title("🔍 OpenAI OSS: Deafult Web Search vs MCP Comparison")
st.markdown("Compare OpenAI's built-in web search with Bright Data MCP integration")

# Input section
st.subheader("📝 Enter your query")
default_query = "Give me the exact content of: https://www.glassdoor.co.uk/Salary/Microsoft-San-Francisco-Salaries-EI_IE1651.0,9_IL.10,23_IM759.htm"
query = st.text_area("Query:", value=default_query, height=100)

# Button to trigger both approaches
if st.button("🚀 Run Both Approaches", type="primary", use_container_width=True):
    if not query.strip():
        st.error("Please enter a query!")
    else:
        st.subheader("📊 Results Comparison")
        
        # Create two columns for side-by-side comparison
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("### 🌐 OpenAI-SS Web Search")
            with st.container():
                start_time = time.time()
                with st.spinner("Searching with deafult Web Search..."):
                    web_search_result = openrouter_web_search(query)
                web_search_time = time.time() - start_time
                
                st.success(f"✅ Completed in {web_search_time:.2f}s")
                
                # Display result in expandable section
                with st.expander("View Full Response", expanded=True):
                    st.markdown(f"```\n{web_search_result}\n```")
        
        with col2:
            st.markdown("### 🔧 OpenAIOSS + Bright Data MCP")
            with st.container():
                start_time = time.time()
                with st.spinner("Processing with MCP approach..."):
                    mcp_result = asyncio.run(openrouter_mcp_search(query))
                mcp_time = time.time() - start_time
                
                st.success(f"✅ Completed in {mcp_time:.2f}s")
                
                # Display result in expandable section
                with st.expander("View Full Response", expanded=True):
                    st.markdown(f"```\n{mcp_result}\n```")
        

# Information section
st.sidebar.header("ℹ️ About")
st.sidebar.markdown("""
**OpenRouter Web Search:**
- Uses built-in `web_search_options`
- Model: `openai/gpt-oss-120b:online`
- Direct integration with OpenRouter

**MCP Approach:**
- Uses Bright Data MCP server
- Model: `openai/gpt-oss-120b`
- Custom tool integration
- More control over scraping
""")

st.sidebar.header("🔧 Features")
st.sidebar.markdown("""
- **Side-by-side comparison**
- **Performance metrics**
- **Real-time execution**
- **Error handling**
- **Expandable results**
""")

# Footer
st.markdown("---")
st.markdown("Built with Streamlit • Powered by OpenRouter & Bright Data MCP")