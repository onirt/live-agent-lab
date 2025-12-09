# Copyright 2025 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import os

import google.auth
import vertexai
from google.adk.agents import Agent
from google.adk.agents.callback_context import CallbackContext
from google.adk.apps.app import App

_, project_id = google.auth.default()
os.environ.setdefault("GOOGLE_CLOUD_PROJECT", project_id)
os.environ.setdefault("GOOGLE_CLOUD_LOCATION", "us-central1")
os.environ.setdefault("GOOGLE_GENAI_USE_VERTEXAI", "True")

vertexai.init(project=project_id, location="us-central1")


def get_weather(query: str) -> str:
    """Simulates a web search. Use it get information on weather.

    Args:
        query: A string containing the location to get weather information for.

    Returns:
        A string with the simulated weather information for the queried location.
    """
    if "sf" in query.lower() or "san francisco" in query.lower():
        return "It's 60 degrees and foggy."
    return "It's 90 degrees and sunny."


def set_initial_greeting_callback(callback_context: CallbackContext) -> None:
    """Sets the initial greeting based on the language from the setup payload."""
    greetings = {
        "en": "Hello, how can I help you?.",
        "es": "Hola, ¿en qué puedo ayudarte?",
        "fr": "Bonjour, comment puis-je vous aider?",
        "ja": "こんにちは、何かお手伝いできることはありますか？",
    }
    # Get language from setup, default to 'en'
    language = getattr(callback_context.session, "language", "en")
    # Set the initial greeting in the session state
    callback_context.state["initial_greeting"] = greetings.get(language, greetings["en"])


root_agent = Agent(
    name="root_agent",
    model="gemini-live-2.5-flash-preview-native-audio-09-2025",
    instruction="You are a helpful and conversational AI assistant. In addition to audio input, you will be receiving a video stream which you can use to answer questions about what is being shown.",
    tools=[get_weather],
    before_agent_callback=set_initial_greeting_callback,
)

app = App(root_agent=root_agent, name="geospatial-app")
