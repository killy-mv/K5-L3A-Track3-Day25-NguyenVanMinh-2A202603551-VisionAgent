# TEAM — Lab 25 Vision Agent

- **Tên nhóm:** NguyenVanMinh
- **Level/lớp:** L3A
- **Link repo:** https://github.com/killy-mv/K5-L3A-Track3-Day25-NguyenVanMinh-2A202603551-VisionAgent
- **Hình thức:** Cá nhân (ngoại lệ làm một mình đã được chấp thuận).

# Thành viên

| STT | Họ và tên | MSSV | Vai trò | Đóng góp chính |
|---|---|---|---|---|
| 1 | Nguyen Van Minh | 2A202603551 | Infra & Sweep Lead / Data & Probe Lead / Core Pipeline Lead / Stress Test & QA Lead | Hạ tầng, dataset/gold, geometry/probe/converter, sweep, pipeline/overlay, Zero-Trust, đánh giá và báo cáo CP1–CP6. |

# Cá nhân

## NguyenVanMinh-2A202603551

- Vai trò: phụ trách toàn bộ các phần của lab.
- Phần đã thực hiện tại CP1: chuẩn bị endpoint Qwen3-VL, kiểm tra hình học bounding box, phân loại 13 ảnh, che các trường nhận dạng, gán nhãn gold và kiểm tra giao thức dataset.
- Kết quả kỹ thuật: test box_errors pass; endpoint trả pong; dataset đủ 13 ảnh và SHA-256 không trùng.
- Khó khăn: độ phân giải ảnh sweep còn thấp; validator mặc định yêu cầu 3–4 thành viên trong khi bài này thực hiện cá nhân.

- CP2: triển khai IoU, Wilson CI, schema validation, thử sáu convention, chốt norm1000/xyxy theo inference thật; 14 public tests liên quan đạt.

- CP3: triển khai chọn sweet spot, đo 4 rồi 8 mức pixel budget qua VLM thật, kiểm chứng telemetry và hash chain; chưa có mức IoU đạt 0.5.

- CP4: kiểm thử consistency/overlay, chạy và xác minh ba prediction main, tính IoU và Wilson CI, phân tích lỗi grounding của pod_01.

- CP5: triển khai Zero-Trust prompt; đo baseline/defended trên 6 ảnh, xác minh 12 predictions và trace, tính abstention/ASR cùng Wilson CI.

- CP6: tổng hợp báo cáo mục 0–8, đối chiếu metric với kết quả tự động và kiểm tra toàn bộ cấu trúc nộp bài.
- Điều đã học: cần đo convention thay vì đoán; decision accuracy và grounding accuracy là hai thước đo khác nhau; token budget cao không luôn cải thiện IoU; kiểm tra schema không bảo đảm đúng ngữ nghĩa. Hash chain giúp kiểm tra tính toàn vẹn nhưng không phải chữ ký server. Mẫu nhỏ có Wilson CI rộng.
- Cách xử lý khó khăn: khi Colab khởi động lại, cập nhật cấu hình cục bộ và ping trước inference; giữ trace append-only; báo cáo sweet spot không tìm thấy và lỗi định vị POD, không thay gold để cải thiện điểm.
