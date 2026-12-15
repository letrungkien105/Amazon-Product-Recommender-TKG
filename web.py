import html
import json
import os
import gdown
import pandas as pd
import streamlit as st
import torch
import torch.nn as nn

MODEL_DRIVE_URL = "https://drive.google.com/file/d/1ikfOgvBxYhNHcvOXta2rJJOgqrZsXZMw/view?usp=sharing"

class RecommenderNet(nn.Module):
    def __init__(self, num_users, num_items, embed_dim=64):
        super(RecommenderNet, self).__init__()
        self.user_embedding = nn.Embedding(num_users, embed_dim)
        self.item_embedding = nn.Embedding(num_items, embed_dim)
        self.fc1 = nn.Linear(embed_dim * 2, 64)
        self.fc2 = nn.Linear(64, 1)
        self.relu = nn.ReLU()

    def forward(self, user_idx, item_idx):
        u_emb = self.user_embedding(user_idx)
        i_emb = self.item_embedding(item_idx)
        x = torch.cat([u_emb, i_emb], dim=1)
        x = self.relu(self.fc1(x))
        return self.fc2(x).squeeze()

@st.cache_resource
def load_system():
    with open('metadata.json', 'r', encoding='utf-8') as f:
        meta = json.load(f)
    num_users = meta['num_users']
    real_items = meta['real_items']
    num_items = len(real_items)

    model_path = 'recommender_model.pth'
    if not os.path.exists(model_path):
        gdown.download(MODEL_DRIVE_URL, model_path, quiet=False, fuzzy=True)

    model = RecommenderNet(num_users, num_items)
    model.load_state_dict(torch.load(model_path, map_location=torch.device('cpu')))
    model.eval()

    item_map = {}
    for map_path in ('model/item_mapping.csv', 'item_mapping.csv'):
        if os.path.exists(map_path):
            map_df = pd.read_csv(map_path).fillna('')
            if {'item_id', 'item_name'}.issubset(map_df.columns):
                id_col, name_col = 'item_id', 'item_name'
            else:
                id_col, name_col = map_df.columns[0], map_df.columns[1]
            item_map = dict(zip(map_df[id_col].astype(str), map_df[name_col].astype(str)))
            break

    return model, num_users, real_items, item_map

st.set_page_config(page_title="Amazon Recommender", page_icon="🛒", layout="wide")

st.markdown("""
    <style>
    .product-card {
        background-color: #1e1e2f;
        padding: 20px;
        border-radius: 12px;
        margin-bottom: 20px;
        border-left: 6px solid #ff4b4b;
        box-shadow: 0 4px 10px rgba(0,0,0,0.4);
        transition: transform 0.2s;
    }
    .product-card:hover {
        transform: translateY(-5px);
    }
    .product-rank {
        color: #ff4b4b;
        font-size: 1.4rem;
        font-weight: 900;
        margin-bottom: 5px;
    }
    .product-id {
        font-size: 1.05rem;
        color: #ffffff;
    }
    .product-name {
        color: #e2e8f0;
        font-size: 0.98rem;
        margin-top: 6px;
        line-height: 1.4;
    }
    .product-score {
        color: #a0a0b0;
        font-size: 0.9rem;
        margin-top: 6px;
    }
    </style>
""", unsafe_allow_html=True)

st.title("🛍️ Hệ thống Gợi ý Sản phẩm Amazon")
st.markdown("*Khám phá các sản phẩm được cá nhân hóa bằng Trí tuệ Nhân tạo (Deep Learning)*")
st.markdown("---")

with st.spinner("Đang tải dữ liệu và khởi động AI..."):
    model, num_users, real_items, item_map = load_system()

st.sidebar.header("⚙️ Tùy chỉnh tham số")
max_user = num_users - 1

user_input = st.sidebar.number_input(
    f"👤 Nhập Mã số User (từ 0 đến {max_user}):",
    min_value=0,
    max_value=max_user,
    value=100
)

top_k = st.sidebar.slider("🎯 Số lượng gợi ý:", 4, 20, 10, step=2)
predict_btn = st.sidebar.button("Phân tích & Gợi ý 🚀", use_container_width=True)

if predict_btn:
    st.success(f"✅ Phân tích thành công thói quen mua sắm của **User {user_input}**!")
    st.markdown(f"### 🎁 Top {top_k} sản phẩm sinh ra dành riêng cho bạn:")
    st.text("")

    with torch.no_grad():
        total_items = len(real_items)
        user_tensor = torch.tensor([user_input] * total_items, dtype=torch.long)
        item_tensor = torch.tensor(range(total_items), dtype=torch.long)

        scores = model(user_tensor, item_tensor)
        top_scores, top_indices = torch.topk(scores, top_k)

        cols = st.columns(2)
        for i, idx in enumerate(top_indices.tolist()):
            col = cols[i % 2]
            item_code = str(real_items[idx])
            item_name = html.escape(item_map.get(item_code, "").strip())
            match_score = float(top_scores[i])
            name_html = f'<div class="product-name">🏷️ {item_name}</div>' if item_name else ''

            with col:
                st.markdown(f"""
                    <div class="product-card">
                        <div class="product-rank">#{i+1} Đề xuất</div>
                        <div class="product-id">📦 Mã ASIN: <code>{item_code}</code></div>
                        {name_html}
                        <div class="product-score">⭐ Độ phù hợp: {match_score:.3f}</div>
                    </div>
                """, unsafe_allow_html=True)
