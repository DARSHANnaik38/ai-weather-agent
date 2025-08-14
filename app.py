# --- 1. Imports ---
import os
import requests
import json
from fuzzywuzzy import process
from flask import Flask, request, jsonify, send_from_directory # Added send_from_directory
from flask_cors import CORS 

from langchain_groq import ChatGroq
from langchain.tools import tool
from langchain.agents import AgentExecutor, create_tool_calling_agent
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

# --- 2. Create the Flask App ---
app = Flask(__name__)
CORS(app) 

# --- 3. The Agent's Components ---

def load_cities_from_json(filepath="data/indian_cities.json"):
    try:
        with open(filepath, 'r') as f: data = json.load(f)
        all_cities = []
        for city_list in data.values(): all_cities.extend(city_list)
        return all_cities
    except FileNotFoundError: return []

INDIAN_CITIES = load_cities_from_json()

@tool
def get_weather_with_autocorrect(location: str) -> str:
    """Use this tool to get the current weather for an Indian city. It will automatically correct spelling mistakes."""
    
    corrected_location = location
    if INDIAN_CITIES:
        best_match, score = process.extractOne(location, INDIAN_CITIES)
        if score >= 80:
            corrected_location = best_match
    
    api_key = os.environ.get("OPENWEATHER_API_KEY")
    if not api_key: return "Error: OpenWeatherMap API key not found."
    
    url = f"http://api.openweathermap.org/data/2.5/weather?q={corrected_location}&appid={api_key}&units=metric"
    try:
        response = requests.get(url)
        response.raise_for_status()
        data = response.json()
        weather_desc = data['weather'][0]['description']
        temp = data['main']['temp']
        
        if corrected_location.lower() != location.lower():
             return f"Displaying results for '{corrected_location}': The current weather is {temp}°C with {weather_desc}."
        else:
             return f"The current weather in {location} is {temp}°C with {weather_desc}."

    except Exception as e: 
        return f"Error: Could not retrieve weather for '{location}'. Please ensure it is a valid city name."

tools = [get_weather_with_autocorrect]
llm = ChatGroq(model_name="llama3-70b-8192")
prompt = ChatPromptTemplate.from_messages([
    ("system", "You are an enthusiastic and knowledgeable tour guide for India. After you get the weather, you MUST use your own general knowledge to add a short, interesting sentence about why that city is popular."),
    ("user", "{input}"),
    MessagesPlaceholder(variable_name="agent_scratchpad"),
])
agent = create_tool_calling_agent(llm, tools, prompt)
agent_executor = AgentExecutor(agent=agent, tools=tools, verbose=True)

# --- 4. API Endpoints ---

@app.route("/")
def home():
    # This now serves your main index.html file
    return send_from_directory('.', 'index.html')

# NEW: Route to serve the JSON data file
@app.route("/data/<path:path>")
def send_data(path):
    return send_from_directory('data', path)

@app.route("/ask", methods=['POST'])
def ask_agent():
    data = request.get_json()
    user_question = data.get("question")

    if not user_question:
        return jsonify({"error": "No question provided"}), 400

    try:
        response = agent_executor.invoke({"input": user_question})
        return jsonify({"answer": response['output']})
    except Exception as e:
        return jsonify({"error": f"An error occurred: {str(e)}"}), 500

# --- 5. Run the App ---
if __name__ == "__main__":
    app.run(debug=True, port=5001)
