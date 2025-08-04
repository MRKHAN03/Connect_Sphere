import streamlit as st
import torch
import torch.nn.functional as F
from torch_geometric.nn import GATConv, GCNConv, BatchNorm
from torch_geometric.data import Data
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import networkx as nx
import matplotlib.pyplot as plt
import plotly.graph_objects as go
from sklearn.decomposition import PCA
import pandas as pd
import numpy as np
import os
from datetime import datetime

# --- Config ---
CONFIG = {
    'csv_path': 'Casual.csv',  # CSV must include a 'Name' column
    'model_path': 'final_enhanced_gcn_model.pth',
    'feedback_path': 'user_feedback.csv',  # Path to save feedback data
    'thresholds': {
        'graph': 0.7,
        'new_user': 0.6
    }
}

# --- Dropdown options ---
ROLES = ["Finance", "Education", "Student", "Technology", "Entrepreneurship", "Creative", "Airforce"]
EXPERIENCE = ["Less than 1 year", "1-3 years", "4-7 years", "8-15 years", "16+ years"]
LOCATIONS = ["Bangalore", "Belgaum", "Gadhinglaj", "Hyderabad"]
IDEALS = ["A mix of both", "Formal professional meeting", "Casual coffee or drink"]
MOTIVATIONS = [
    "Expanding my professional network",
    "Making new friends and social connections",
    "Learning about industry trends",
    "Finding new career opportunities"
]
INTERESTS = [
    "FinTech & Investment Strategies",
    "AI & Machine Learning",
    "Leadership & Career Growth",
    "Healthcare Innovations",
    "Marketing & Branding"
]
YES_NO = ["Yes", "No"]
RECOMM_PREF = ["In-app suggestions", "Email newsletters", "Push notifications", "Personalized calendar invites"]
INFO_PREF = [
    "Attendee demographics (e.g., industries, experience levels)",
    "Reviews and ratings from past attendees",
    "Detailed agenda and speaker lineup",
    "Networking format (structured vs. casual)"
]

# Feedback rating options
RATING_OPTIONS = ["1 - Poor", "2 - Fair", "3 - Good", "4 - Very Good", "5 - Excellent"]

# --- Navigation ---
def initialize_session_state():
    if 'page' not in st.session_state:
        st.session_state.page = 'recommender'
    if 'recommendations' not in st.session_state:
        st.session_state.recommendations = []
    if 'user_info' not in st.session_state:
        st.session_state.user_info = {}

def navigation():
    cols = st.columns([1, 1])
    with cols[0]:
        if st.button('Recommender System', use_container_width=True):
            st.session_state.page = 'recommender'
    with cols[1]:
        if st.button('Feedback Form', use_container_width=True):
            st.session_state.page = 'feedback'
    
    st.divider()

# --- Data Loading & Caching ---
@st.cache_data
def load_dataset(path):
    df = pd.read_csv(path).fillna('')
    feature_cols = [c for c in df.columns if c != 'Name']
    df['full_text'] = df[feature_cols].astype(str).agg(' | '.join, axis=1)
    return df

@st.cache_resource
def get_encoder():
    return SentenceTransformer('all-MiniLM-L6-v2')

@st.cache_data
def compute_embeddings(text_list):
    model = get_encoder()
    embeddings = model.encode(text_list, show_progress_bar=False)
    return torch.tensor(embeddings, dtype=torch.float)

@st.cache_data
def build_graph(embeddings, threshold):
    sim = cosine_similarity(embeddings)
    edges = [(i, j) for i in range(len(sim)) for j in range(len(sim))
             if i != j and sim[i][j] > threshold]
    return torch.tensor(edges, dtype=torch.long).t().contiguous()

# --- GCN/GAT Model Definition ---
class EnhancedGCN(torch.nn.Module):
    def __init__(self, input_dim, use_attention=True):
        super().__init__()
        hid = [128, 64, 48]
        out_dim = 32
        self.use_attention = use_attention
        if use_attention:
            self.conv1 = GATConv(input_dim, hid[0])
            self.conv2 = GATConv(hid[0], hid[1])
            self.conv3 = GATConv(hid[1], hid[2])
            self.conv4 = GATConv(hid[2], out_dim)
        else:
            self.conv1 = GCNConv(input_dim, hid[0]); self.bn1 = BatchNorm(hid[0])
            self.conv2 = GCNConv(hid[0], hid[1]); self.bn2 = BatchNorm(hid[1])
            self.conv3 = GCNConv(hid[1], hid[2]); self.bn3 = BatchNorm(hid[2])
            self.conv4 = GCNConv(hid[2], out_dim)
        self.dropout = torch.nn.Dropout(0.35)

    def forward(self, x, edge_index):
        x = F.relu(self.conv1(x, edge_index))
        if not self.use_attention: x = self.bn1(x)
        x = self.dropout(x)
        x = F.relu(self.conv2(x, edge_index))
        if not self.use_attention: x = self.bn2(x)
        x = self.dropout(x)
        x = F.relu(self.conv3(x, edge_index))
        if not self.use_attention: x = self.bn3(x)
        x = self.dropout(x)
        return self.conv4(x, edge_index)

# --- Model & Data Preparation ---
@st.cache_resource
def load_model(input_dim):
    device = torch.device('cpu')
    model = EnhancedGCN(input_dim)
    model.load_state_dict(torch.load(CONFIG['model_path'], map_location=device))
    model.eval()
    return model

@st.cache_resource
def prepare_data():
    df = load_dataset(CONFIG['csv_path'])
    embeddings = compute_embeddings(df['full_text'].tolist())
    encoder = get_encoder()
    edge_index = build_graph(embeddings.numpy(), CONFIG['thresholds']['graph'])
    return df, Data(x=embeddings, edge_index=edge_index), encoder

# --- Recommendation & Visualization ---
def recommend_and_visualize(model, data, encoder, user_input_text, df):
    existing = data.x.cpu().numpy()
    new_embed = encoder.encode([user_input_text])
    new_tensor = torch.tensor(new_embed, dtype=torch.float)

    sim = cosine_similarity(new_embed, existing)[0]
    idxs = [i for i, v in enumerate(sim) if v > CONFIG['thresholds']['new_user']]
    new_edges = [(i, len(existing)) for i in idxs] + [(len(existing), i) for i in idxs]
    if not new_edges:
        return [], None, None

    orig_edges = data.edge_index.t().cpu().numpy().tolist()
    all_edges = orig_edges + new_edges
    edge_index = torch.tensor(all_edges, dtype=torch.long).t().contiguous()

    all_x = torch.cat([data.x, new_tensor], dim=0)
    new_data = Data(x=all_x, edge_index=edge_index)

    with torch.no_grad():
        emb = F.normalize(model(new_data.x, new_data.edge_index), dim=1)
    scores = torch.matmul(emb, emb.T)[-1]
    top = torch.topk(scores, 6).indices.tolist()
    recs = [i for i in top if i != len(existing)][:5]

    # Create 2D network graph with matplotlib (static)
    fig2d = plt.figure()
    G = nx.Graph()
    for i in range(all_x.size(0)): G.add_node(i)
    for u, v in all_edges: G.add_edge(u, v)
    pos = nx.spring_layout(G, seed=42)
    nx.draw(G, pos, with_labels=True)
    
    # Create interactive 3D graph with Plotly
    red = PCA(n_components=3).fit_transform(emb.cpu().numpy())
    
    # Create node labels
    labels = []
    for i in range(len(red)-1):
        labels.append(df.iloc[i]['Name'])
    labels.append('You')  # The last node is the user
    
    # Create node colors
    colors = ['blue'] * (len(red)-1) + ['red']  # All existing nodes blue, user node red
    
    # Highlight recommended connections
    for idx in recs:
        colors[idx] = 'green'  # Recommended nodes in green
    
    # Create the 3D scatter plot for nodes
    node_trace = go.Scatter3d(
        x=red[:, 0],
        y=red[:, 1],
        z=red[:, 2],
        mode='markers+text',
        text=labels,
        textposition="top center",
        hoverinfo='text',
        marker=dict(
            size=10,
            color=colors,
            opacity=0.8
        )
    )
    
    # Create edges as 3D lines
    edge_x = []
    edge_y = []
    edge_z = []
    
    for u, v in all_edges:
        edge_x.extend([red[u, 0], red[v, 0], None])
        edge_y.extend([red[u, 1], red[v, 1], None])
        edge_z.extend([red[u, 2], red[v, 2], None])
    
    edge_trace = go.Scatter3d(
        x=edge_x,
        y=edge_y,
        z=edge_z,
        mode='lines',
        line=dict(width=1, color='gray'),
        hoverinfo='none'
    )
    
    # Create the figure
    fig3d = go.Figure(data=[edge_trace, node_trace])
    fig3d.update_layout(
        title='Interactive 3D Graph of User Connections',
        scene=dict(
            xaxis=dict(showbackground=False),
            yaxis=dict(showbackground=False),
            zaxis=dict(showbackground=False),
        ),
        margin=dict(l=0, r=0, b=0, t=40),
        showlegend=False,
        hovermode='closest'
    )

    return recs, fig2d, fig3d

# --- Save Feedback ---
def save_feedback(feedback_data):
    # Check if feedback file exists
    file_exists = os.path.isfile(CONFIG['feedback_path'])
    
    # Convert feedback to DataFrame row
    feedback_df = pd.DataFrame([feedback_data])
    
    # Save to CSV (append if file exists, create new if not)
    if file_exists:
        feedback_df.to_csv(CONFIG['feedback_path'], mode='a', header=False, index=False)
    else:
        feedback_df.to_csv(CONFIG['feedback_path'], index=False)
    
    return True

# --- Recommender Page ---
def recommender_page():
    st.title("ConnectSphere")
    with st.form(key='user_input'):
        role = st.selectbox('Current role and industry', ROLES)
        experience = st.selectbox('Professional experience', EXPERIENCE)
        location = st.selectbox('Location', LOCATIONS)
        ideal = st.selectbox('Ideal networking experience', IDEALS)
        motivation = st.selectbox('What motivates you most when networking?', MOTIVATIONS)
        interest = st.selectbox('Future Interests', INTERESTS)
        leisure = st.selectbox('Interested in events combining professional content with leisure activities?', YES_NO)
        rec_pref = st.selectbox('How do you prefer to receive new event recommendations?', RECOMM_PREF)
        attended = st.selectbox('Have you attended an event based on a networking app recommendation before?', YES_NO)
        info = st.selectbox('What additional information would help you decide?', INFO_PREF)
        submit = st.form_submit_button('Get Recommendations')

    if submit:
        # Store user inputs in session state for feedback form
        st.session_state.user_info = {
            'role': role,
            'experience': experience,
            'location': location,
            'ideal': ideal,
            'motivation': motivation,
            'interest': interest,
            'leisure': leisure,
            'rec_pref': rec_pref,
            'attended': attended,
            'info': info
        }
        
        df, data, encoder = prepare_data()
        model = load_model(data.x.shape[1])
        user_input_text = (
            f"{role} | {experience} | {location} | {ideal} | {motivation} | "
            f"{interest} | {leisure} | {rec_pref} | {attended} | {info}"
        )
        recs, fig2d, fig3d = recommend_and_visualize(model, data, encoder, user_input_text, df)
        
        if not recs:
            st.write("No similar users found. Try broadening your criteria.")
        else:
            # Store recommendations in session state for feedback form
            st.session_state.recommendations = []
            
            # figure out which fields we compare
            feature_cols = [c for c in df.columns if c not in ['Name', 'full_text']]
            user_vals = dict(zip(
                feature_cols,
                [role, experience, location, ideal, motivation, interest, leisure, rec_pref, attended, info]
            ))

            st.write("### Recommended Connections (with Justifications)")
            for idx in recs:
                row = df.iloc[idx]
                # find exact matches
                matches = [col for col in feature_cols if str(row[col]) == str(user_vals[col])]
                if not matches:
                    # fallback to showing their main interest
                    matches = [f"shared interest: {row[feature_cols[5]]}"]
                justification = ", ".join(matches)
                st.session_state.recommendations.append(row['Name'])
                st.write(f"- **{row['Name']}** — matched on _{justification}_")

            # Display the 3D interactive graph
            st.subheader("3D Network Graph (Interactive)")
            st.plotly_chart(fig3d, use_container_width=True)
            st.info("💡 Tip: You can rotate, zoom, and pan this 3D graph. Click and drag to rotate, scroll to zoom, and right-click and drag to pan.")
            
            # Prompt user to leave feedback
            st.success("Thanks for using our recommender! Please consider providing feedback to help us improve.")
            if st.button("Go to Feedback Form"):
                st.session_state.page = 'feedback'

# --- Feedback Page ---
def feedback_page():
    st.title("Feedback Form")
    
    # Check if recommendations exist
    has_recommendations = len(st.session_state.recommendations) > 0
    
    if has_recommendations:
        st.write("### Your Recent Recommendations")
        for rec in st.session_state.recommendations:
            st.write(f"- {rec}")
        st.divider()
    
    st.write("### Please rate your experience with our recommender system")
    
    with st.form(key="feedback_form"):
        # Question 1: Overall satisfaction
        q1 = st.select_slider(
            "1. How would you rate the overall quality of recommendations?",
            options=RATING_OPTIONS
        )
        
        # Question 2: Relevance of recommendations
        q2 = st.select_slider(
            "2. How relevant were the recommended connections to your networking goals?",
            options=RATING_OPTIONS
        )
        
        # Question 3: 3D visualization
        q3 = st.select_slider(
            "3. How helpful was the interactive 3D graph for understanding connections?",
            options=RATING_OPTIONS
        )
        
        # Question 4: User interface
        q4 = st.select_slider(
            "4. How would you rate the ease of use of our interface?",
            options=RATING_OPTIONS
        )
        
        # Question 5: Open feedback
        q5 = st.text_area(
            "5. Please share any suggestions for improving our recommender system:",
            height=150
        )
        
        # Optional: Email for follow-up
        email = st.text_input("Email (optional - if you'd like us to follow up):")
        
        submit_feedback = st.form_submit_button("Submit Feedback")
    
    if submit_feedback:
        # Prepare feedback data
        feedback_data = {
            'timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            'overall_rating': q1[0],  # Extract just the number
            'relevance_rating': q2[0],
            'visualization_rating': q3[0],
            'interface_rating': q4[0],
            'suggestions': q5,
            'email': email
        }
        
        # Add user profile info if available
        if st.session_state.user_info:
            for key, value in st.session_state.user_info.items():
                feedback_data[f'user_{key}'] = value
        
        # Add recommendation info if available
        if has_recommendations:
            feedback_data['num_recommendations'] = len(st.session_state.recommendations)
            for i, rec in enumerate(st.session_state.recommendations):
                feedback_data[f'recommendation_{i+1}'] = rec
        
        # Save feedback to CSV
        success = save_feedback(feedback_data)
        
        if success:
            st.success("Thank you for your feedback! We appreciate your input.")
            st.balloons()
            # Add button to return to recommender
            if st.button("Return to Recommender"):
                st.session_state.page = 'recommender'
        else:
            st.error("There was an error saving your feedback. Please try again.")

# --- Main App ---
def main():
    initialize_session_state()
    navigation()
    
    if st.session_state.page == 'recommender':
        recommender_page()
    elif st.session_state.page == 'feedback':
        feedback_page()

if __name__ == "__main__":
    main()