# Báo cáo Day 19 · Active learning

Giữ các đề mục và điền nội dung vào từng chỗ trống. Nếu chưa có dữ liệu, điền `N/A` và lý do. Giữ thông tin cá nhân ngoài báo cáo.

## 1. Dữ liệu

- **Weight khởi tạo** `yolo26n.pt` (YOLO26 nano, trọng số COCO), dùng chung cho baseline và mọi vòng. Cấu hình cố định: 50 epoch, `imgsz=640`, `freeze=23` (chỉ train đầu phát hiện), seed 19.
- **Số ảnh test và số box theo từng lớp** (`car`, `truck`, `pedestrian`) 30 ảnh (đoạn ghi R04, R05, R06; mỗi đoạn 10 ảnh), 115 box: `car` 98 · `truck` 6 · `pedestrian` 11. Một ảnh không có vật đạt tiêu chí (d19_267, duyệt với 0 box). Box nhỏ chiếm tỷ lệ lớn: chiều cao trung vị 29 px, 41/115 box cao dưới 24 px. Sau khi chốt test, tôi phát hiện một lỗi nhãn: ở d19_084, chiếc sedan bạc cận cảnh bên phải bị gán `pedestrian` thay vì `car`. Tôi giữ nguyên test đã chốt theo quy tắc và tính đến lỗi này khi phân tích (mục 4, 5). Như vậy số `pedestrian` thật là 10 và `car` là 99.
- **Cách tôi chọn 20 ảnh vòng 0 và lý do** Tôi bắt đầu từ `al.py init --seed 42`. Danh sách này trải đều 7 đoạn ghi của pool (R01, R02, R03, R07, R08, R09 mỗi đoạn 3 ảnh, R10 2 ảnh) và có nhiều điều kiện ánh sáng (nắng gắt, ngược sáng, chiều tối, bóng râm). Tôi đổi tay 2 ảnh: d19_047 → d19_033, vì d19_047 gần trùng cảnh d19_007 (cùng R07, cách 3 giây) còn d19_033 là cảnh khu dân cư khác có SUV cận cảnh; d19_039 → d19_008, vì d19_039 là đường cao tốc trống, gần như không có vật, còn d19_008 là ngã tư đông xe, có van. Tôi giữ hai ảnh chói nắng không có vật đạt tiêu chí (d19_195, d19_278) để model gặp cả ảnh nền khó. Kết quả gán: 46 `car`, 4 `truck`, 9 `pedestrian`.
- **Quy ước tôi tự thêm khi gán nhãn** (kèm ID ảnh nếu có) Bán tải kéo rơ-moóc: chỉ vẽ box cho bán tải, lớp `car` (thùng thấp chuẩn), box dừng ở đuôi xe, không gán rơ-moóc. Người đang lấy đồ ở cốp xe: vẽ hai box chồng nhau, box `car` ôm trọn phần xe nhìn thấy ở hai bên người, box `pedestrian` ôm phần người nhìn thấy. Xe buýt (ví dụ d19_093) không gán. Ảnh chói nắng không thấy rõ vật (d19_195, d19_278) được duyệt với 0 box. Khi soát pre-label, các bán tải thùng thấp và SUV model đoán `truck` được đổi về `car`.

## 2. Kết quả từng phase

Dán bảng từ `results/summary.md` sau khi chạy `python3 tools/al.py summary`.

**AP50** đo chất lượng phát hiện của từng lớp ở ngưỡng [IoU](docs/GUIDELINE.md#2-cách-vẽ-box) 0,50. **mAP50** là trung bình AP50 của các lớp có nhãn trong bộ test. Dấu `–` nghĩa là chỉ số chưa xác định, chẳng hạn AP50 của một lớp không có nhãn test.

| Model | Ảnh train | mAP50 | Precision | Recall | F1 | AP50 car | AP50 truck | AP50 pedestrian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 0.550 | 0.796 | 0.678 | 0.732 | 0.741 | 0.202 | 0.707 |
| round0 | 20 | 0.643 | 0.833 | 0.783 | 0.807 | 0.873 | 0.486 | 0.570 |
| round1 | 35 | 0.672 | 0.899 | 0.774 | 0.832 | 0.881 | 0.608 | 0.527 |
| round2 | 50 | 0.697 | 0.869 | 0.809 | 0.838 | 0.893 | 0.595 | 0.604 |

Số lượng theo lớp ở conf ≥ 0,25 (gt / tp / fp / fn), lấy từ `metrics.json`:

| Model | car | truck | pedestrian |
|---|---|---|---|
| baseline | 98 / 68 / 7 / 30 | 6 / 3 / 12 / 3 | 11 / 7 / 1 / 4 |
| round0 | 98 / 81 / 4 / 17 | 6 / 4 / 10 / 2 | 11 / 5 / 4 / 6 |
| round1 | 98 / 81 / 7 / 17 | 6 / 3 / 2 / 3 | 11 / 5 / 1 / 6 |
| round2 | 98 / 84 / 9 / 14 | 6 / 4 / 3 / 2 | 11 / 5 / 2 / 6 |

## 3. Từng vòng active learning

Dùng số ảnh trong `selections/roundN.txt` làm mẫu số. Lấy số box từ `labels/roundN.edits.json`. Nếu còn ảnh chưa duyệt, ghi lý do.

| Vòng | Số ảnh đã duyệt / số ảnh được chọn | Số box giữ / chỉnh / đổi lớp / thêm / xóa | ID ảnh bất định tiêu biểu và vì sao model phân vân |
|---|---:|---|---|
| round1 | 15 / 15 | 63 / 1 / 2 / 9 / 8 | d19_119 (u = 0,975, R07): pre-label có 2 `truck`, tôi đổi 1 về `car`; model phân vân ranh giới `car`/`truck`. d19_086 (u = 0,919): pre-label có 1 `truck` thừa, tôi xóa. d19_288 (u = 0,884, R01): model đoán 1 `pedestrian` ở chỗ là xe, tôi đổi lớp thành `car`; cảnh đông, nhiều box độ tin cậy quanh 0,5. Model cũng chọn lại d19_047 và d19_051, cảnh xe chở thùng lưới ở R07 mà tôi đã bỏ ở vòng 0. |
| round2 | 15 / 15 | 48 / 1 / 0 / 3 / 1 | d19_153 (u = 0,803, R08): cảnh đông với 12 box conf ≥ 0,05, nhiều xe xa có độ tin cậy trung bình. d19_230 (u = 0,719): 1 box `car` gợi ý là box thừa, tôi xóa. d19_012 (u = 0,692): model chỉ gợi ý 3 `car`, tôi thêm 2 xe bị sót, đều là xe nhỏ ở xa. |

## 4. Phân tích

- **So sánh model sau train với baseline COCO** (dùng AP50 theo từng lớp nếu có) Từ baseline đến round2, mAP50 tăng từ 0,550 lên 0,697 (+0,147). `car` tăng từ 0,741 lên 0,893: TP tăng từ 68 lên 84 và FN giảm từ 30 xuống 14, nghĩa là model bắt được nhiều xe nhỏ ở xa hơn. `truck` tăng từ 0,202 lên 0,595, chủ yếu vì FP giảm từ 12 xuống 3: baseline COCO hay gọi xe con là `truck`. `pedestrian` giảm từ 0,707 xuống 0,604. Precision tăng mạnh nhất ở round1 (0,833 → 0,899) sau khi tôi sửa các pre-label `truck` sai về `car`. Recall tăng rõ ở round0 (0,678 → 0,783) và round2 (0,774 → 0,809).
- Lớp nào cải thiện nhiều nhất, lớp nào kém nhất và vì sao? `truck` cải thiện nhiều nhất về AP50 (+0,393). Theo tôi, COCO xếp nhiều bán tải và SUV lớn vào `truck`, nên baseline nhận nhầm `car` thành `truck` (ví dụ d19_037, d19_070, d19_184, d19_220 ở baseline). Chỉ cần train đầu phát hiện trên nhãn theo guideline là sửa được phần lớn lỗi này. Tuy vậy test chỉ có 6 `truck`, nên mỗi box đúng hoặc sai làm AP50 lệch nhiều (round1 0,608 → round2 0,595 dù TP tăng từ 3 lên 4). `pedestrian` kém nhất và thấp hơn baseline vì ba lý do. Thứ nhất, tập train chỉ có 18 box người trên 50 ảnh, ít hơn nhiều so với dữ liệu người của COCO; với `freeze=23`, đầu phát hiện được train lại trên rất ít ví dụ người. Thứ hai, test có nhiều người nhỏ (FN ở d19_024 và d19_115, cao khoảng 19 px). Thứ ba, lỗi nhãn d19_084 (xe gán là `pedestrian`) tạo cố định 1 FN `pedestrian` và 1 FP `car` ở mọi phase.
- **Lỗi theo ID ảnh** (một ví dụ bỏ sót và một ví dụ nhận nhầm nếu có, kèm giả thuyết cho từng lỗi) *Bỏ sót (round2):* d19_214, chiếc `car` ở bên trái tại (120, 152) cao 16 px, nằm trong vùng bóng tối, không có dự đoán nào chồng lên. Giả thuyết: vật ở đúng ngưỡng 16 px, tối và tương phản thấp; model nano với backbone đóng băng có ít đặc trưng cho vật rất nhỏ. Các FN khác cũng chủ yếu là xe cao 16–18 px (d19_096, d19_139, d19_042). *Nhận nhầm (round2):* d19_272, chiếc bán tải trắng có giá nóc phía sau sedan xám được gán `car`, model đoán `truck` (conf 0,73, IoU 0,91). Giả thuyết: theo guideline, bán tải có giá vẫn là `car`, nhưng hình dạng xe công trình có giá thang rất giống xe tải nhỏ và COCO coi bán tải là `truck`; tập train chỉ có 11 box `truck` để model học lại ranh giới này. d19_084 cũng là một FP `car` (conf 0,87), nhưng đây là lỗi nhãn test chứ không phải lỗi model.
- Ảnh model chọn khác gì so với ảnh tôi tự chọn ở vòng 0? Vòng 0 tôi chọn trải đều 7 đoạn ghi, có cả ảnh không có vật, trung bình 3,0 box/ảnh. Model chọn ảnh đông xe hơn: round1 trung bình 5,0 box/ảnh, round2 3,5 box/ảnh, không có ảnh 0 box. Model cũng tập trung vào vài đoạn ghi: round1 có 5 ảnh R07 và 4 ảnh R03, không có R02. Model chọn đúng các tình huống nó phân vân: ranh giới `car`/`truck` (d19_119, cảnh xe chở thùng lưới d19_047 và d19_051 mà tôi đã loại vì trùng cảnh) và cảnh nhiều xe xa (d19_153). Ở danh sách cho round3, model chọn lại d19_039, ảnh cao tốc trống mà tôi loại ở vòng 0, vì ảnh không có box nào được nhận điểm bất định 0,5. Pre-label ngày càng sát nhãn của tôi: tỷ lệ box giữ nguyên tăng từ 63/74 (85%) ở round1 lên 48/50 (96%) ở round2.

Tìm dự đoán theo ID trong `results/roundN/test_predictions.csv`. Trong `preview.jpg`, box xanh là nhãn test và box đỏ là dự đoán. CSV và preview chỉ hiện dự đoán có độ tin cậy từ 0,25. AP50 còn tính dự đoán dưới ngưỡng này.

Nếu `fn = 0` (bỏ sót) hoặc `fp = 0` (nhận nhầm) trong `metrics.json`, ghi `N/A` cho loại lỗi tương ứng, ví dụ `N/A (FP = 0)`.

## 5. Giới hạn

- Bộ test 30 ảnh từ ba đoạn ghi giới hạn cách tôi diễn giải kết quả như thế nào? Bộ test nhỏ và lệch lớp: 98 `car` nhưng chỉ 6 `truck` và 11 `pedestrian`, nên AP50 của hai lớp này dao động mạnh khi chỉ một box đúng hoặc sai. Một lỗi nhãn (d19_084) đủ làm lệch AP50 `pedestrian`. Ba đoạn ghi test (R04–R06) không có trong pool, nên kết quả đo khả năng tổng quát sang bối cảnh mới; điều này tốt, nhưng mức tăng phụ thuộc vào việc pool có giống R04–R06 hay không. Mỗi vòng chỉ train một lần với một seed, nên mức tăng nhỏ giữa round1 và round2 (+0,025 mAP50) có thể nằm trong dao động ngẫu nhiên. Tôi không có nhóm đối chứng chọn ảnh ngẫu nhiên, nên chưa tách được hiệu quả của active learning khỏi hiệu quả của việc có thêm 15 ảnh mỗi vòng. Ranh giới `car`/`truck` với bán tải độ chế (d19_070, d19_272) có thể được hiểu khác nhau, kể cả trong chính nhãn của tôi.
- Tôi dừng ở vòng nào, vì sao và sẽ làm gì nếu có thêm hai giờ? Tôi dừng sau round2 vì đã hoàn thành đủ hai vòng active learning theo yêu cầu. Model đã chọn 15 ảnh cho round3 (`selections/round3.txt`), nhưng mức tăng mAP50 đã giảm dần (+0,093, +0,029, +0,025). Nếu có thêm hai giờ, tôi sẽ: (1) làm round3; (2) chạy thêm một nhánh đối chứng chọn 15 ảnh ngẫu nhiên mỗi vòng để so với active learning trên cùng bộ test; (3) bổ sung ảnh có `pedestrian` và `truck` vì hai lớp này thiếu dữ liệu nhất; (4) chạy lại mỗi vòng với 2–3 seed để ước lượng độ dao động, và chỉ thử cấu hình khác (`yolo26s`, giảm `freeze`) như thí nghiệm riêng, không dùng điểm test để chọn.
