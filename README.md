# Amazon Product Recommender System (Nhóm 4)

Hệ thống gợi ý sản phẩm thương mại điện tử kết hợp **Đồ thị Tri thức Thời gian (Temporal Knowledge Graph – TKG)** và **Học sâu (Deep Learning)** trên tập dữ liệu *Amazon Fine Food Reviews* — Thực tập tốt nghiệp tại **Công ty Cổ phần Hệ sinh thái 365 (365EJCS)**.

---

## Xem nhanh Demo & Tải đầy đủ
* **Link chạy thử Web App trực tiếp:** [Mở Web App tại đây]([DAN_LINK_STREAMLIT_CUA_ONG_VAO_DAY](https://amazon-recommender-nhom4.streamlit.app/))
* **Video Demo vận hành thực tế:** [Xem Video Demo tại đây](https://drive.google.com/file/d/1vpcc0koVFcyc57dGj-ku2lnOELsjS5Ps/view?usp=sharing)
* **Full Source + Data & Model (Google Drive):** [Tải thư mục đầy đủ tại đây](https://drive.google.com/drive/folders/11dVe8WhmPwBYEMcdRNWAc1JWzzbu4XTX?usp=drive_link)

*(Do tệp dữ liệu và trọng số vượt quá giới hạn dung lượng của GitHub, nhóm lưu trữ bản đầy đủ trên Google Drive.)*

---

## Mở web trên Windows
1. Tải toàn bộ thư mục từ link **Google Drive** ở trên (hoặc tải `web.py` tại repo này và đặt các tệp dữ liệu đúng cấu trúc bên dưới).
2. Đảm bảo máy đã cài **Python 3.9 trở lên**, mở Terminal / CMD ngay tại thư mục chứa `web.py`.
3. Cài đặt các thư viện cần thiết (chỉ cần chạy lần đầu):
   ```bash
   pip install streamlit torch pandas numpy
   ```
4. Khởi chạy Web App:
   ```bash
   streamlit run web.py
   ```
5. Giữ cửa sổ dòng lệnh mở trong khi dùng web, trình duyệt sẽ tự mở giao diện Streamlit. Nhấn `Ctrl + C` trong cửa sổ lệnh để dừng.

---

## Hướng dẫn thao tác khi xem Demo
* **Chọn người dùng (`User ID`):** Nhập mã người dùng bất kỳ trong khoảng `0 – 256.058` (có thể thử nhanh với các hồ sơ mẫu như **User 100** hoặc **User 200**).
* **Tùy chỉnh số lượng gợi ý (`Top-K`):** Kéo thanh trượt chọn từ **4 đến 20 sản phẩm** (ví dụ: `K = 10` hoặc `K = 12`).
* **Xem kết quả:** Hệ thống tự động nạp trọng số `recommender_model.pth`, tính điểm xếp hạng và trả về danh sách mã sản phẩm (ASIN) gợi ý cá nhân hóa theo thời gian thực.

---

## Dữ liệu & Mô hình đi kèm
Cấu trúc thư mục khi chạy cục bộ:
```text
ThucTap/
├── web.py                                   # Giao diện Web App Streamlit
├── Reviews.csv                              # Dữ liệu gốc (286 MB, 568.454 lượt đánh giá)
└── model/
    ├── recommender_model.pth                # Trọng số mạng RecommenderNet đã huấn luyện (80,6 MB)
    └── cleaned_amazon_interactions_full.csv # Dữ liệu tương tác đã làm sạch (257 MB)
```

* **Phương pháp:** Dữ liệu được làm sạch theo khối (*Chunking 100.000 dòng/đợt*), mô hình hóa quan hệ User–Item theo dấu thời gian bằng **TKG + Time-Decay** và huấn luyện mạng học sâu **RecommenderNet** trên Google Colab.
* **Kết quả kiểm định (Top-10):** `Hit Rate@10: 20,90%` | `Recall@10: 9,74%` | `Precision@10: 2,31%` | `NDCG@10: 0,0550` | `Catalog Coverage: 1,01%` | `Latency: 64,73 ms/user`.
