import streamlit as st
import simpy
import random
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np

st.title("Appian Hackathon Prototype")

# -------- Problem 1: Predictive Process Simulation --------
st.header("Predictive Process Simulation")

# User inputs
workers = st.slider("Number of Workers", 1, 10, 3)
sla_threshold = st.slider("SLA Threshold", 5, 50, 20)
incoming_cases = st.slider("Incoming Cases per Hour", 1, 20, 5)
sim_hours = st.slider("Simulation Hours", 1, 12, 8)

queue_len = []

# Simulation functions
def case_arrival(env, queue):
    case_id = 1
    while True:
        yield env.timeout(random.expovariate(incoming_cases))
        queue.append(case_id)
        case_id += 1

def worker_process(env, queue):
    while True:
        if queue:
            queue.pop(0)
            yield env.timeout(random.expovariate(1/0.1))
        else:
            yield env.timeout(0.1)

def monitor_queue(env, queue):
    while True:
        queue_len.append(len(queue))
        yield env.timeout(0.5)

# Run simulation
env = simpy.Environment()
queue = []
env.process(case_arrival(env, queue))
for _ in range(workers):
    env.process(worker_process(env, queue))
env.process(monitor_queue(env, queue))
env.run(until=sim_hours)

st.line_chart(queue_len)

# -------- Problem 2: Intelligent Knowledge Retrieval --------
st.header("Intelligent Knowledge Retrieval")

# Sample knowledge base
documents = [
    {"text": "Flood claims require proof of damage and location.", "source": "Policy_101.pdf, p5"},
    {"text": "Fire claims require police report submission.", "source": "Policy_102.pdf, p3"},
    {"text": "Florida residents have specific flood insurance rules.", "source": "Policy_103.pdf, p10"}
]

# Model + vector database
model = SentenceTransformer('all-MiniLM-L6-v2')
doc_embeddings = np.array([model.encode(doc['text']) for doc in documents])
index = faiss.IndexFlatL2(doc_embeddings.shape[1])
index.add(doc_embeddings)

case_input = st.text_input("Enter Case Context", "Claim Type: Flood, State: Florida")
if case_input:
    query_embedding = model.encode([case_input])
    D, I = index.search(query_embedding, k=2)
    for i in I[0]:
        st.write(f"Suggestion: {documents[i]['text']} (Source: {documents[i]['source']})")