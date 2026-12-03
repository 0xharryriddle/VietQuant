---
id: product_compliance
title: Từ nghiên cứu đến sản phẩm, và tuân thủ
summary: Biến một kết quả thành thứ người khác kiểm tra được, và biết điều gì được nói, điều gì không.
exercises: management_fee, performance_fee, concept_vn_selling
---
## Sau bài này bạn làm được gì

- Đóng gói một kết quả thành bản ghi kiểm tra được thay vì một lời hứa.
- Sàng lọc văn bản tìm lời khuyên hoặc lời hứa.
- Tính phí quản lý và phí thưởng hiệu quả, và biết giới hạn của điều khóa học này nói được.

## Từ backtest đến sản phẩm

Một kết quả chỉ trở thành sản phẩm khi người khác ngoài bạn kiểm tra được nó. Lộ trình dùng trong
khóa học này:

1. **Số lần thử được đếm** và Sharpe giảm phát (bài 5).
2. **Một lockbox** chỉ mở một lần với cấu hình đã đóng băng.
3. **Một Thẻ nghiên cứu** có câu hỏi, giả thuyết, giới hạn và lệnh chạy lại (bài 7), đăng trong
   một kho để người khác tái lập (`docs/registry.md`).
4. **Chi phí trung thực** (bài 6) và một mô phỏng được ghi rõ là mô phỏng.

Người dùng nên thấy một con số thống kê kèm bối cảnh: "trên dữ liệu này, trong giai đoạn này, quy
tắc có Sharpe này; đã thử 12 biến thể; đây là những gì nó bỏ qua". Không phải một dự báo.

## Sàng lọc văn bản của chính bạn

`vietquant.studio.textcheck.compliance_issues` đánh dấu các cụm từ đọc lên như lời khuyên hoặc lời
hứa, bằng tiếng Việt và tiếng Anh. Đây là bộ lọc cho những vấn đề rõ ràng, không thay thế việc rà
soát pháp lý.

```python
from vietquant.studio.textcheck import DISCLAIMER, compliance_issues

bad = "Mua ngay, lãi chắc mỗi tháng"
good = "Backtest cho kết quả 12% trong năm năm; kết quả quá khứ không dự báo tương lai."
print("bị đánh dấu:", compliance_issues(bad, "vi"))
print("sạch:", compliance_issues(good, "vi"))
print(DISCLAIMER["vi"])
```

```output
bị đánh dấu: ["forbidden phrase (vi): 'mua ngay'", "forbidden phrase (vi): 'lãi chắc'"]
sạch: []
Thống kê từ dữ liệu quá khứ, không phải khuyến nghị đầu tư.
```

Hãy mô tả điều đã xảy ra và mức bất định của nó. Đừng bảo người đọc phải mua, bán hay giữ mã
nào, và đừng hứa hẹn một mức lợi suất.

## Phí

Các sản phẩm có phí là phép tính bạn kiểm tra được. Phí quản lý tính trên tài sản theo số ngày nó
bao phủ (quy ước ACT/365 trong bài tập); phí thưởng hiệu quả áp dụng cho phần lãi vượt mức đỉnh
cũ (high-water mark) và ngưỡng lợi suất tối thiểu nếu có. Cả hai được sinh và chấm điểm trong các bài
tập bên dưới.

## Giới hạn của khóa học

Ở Việt Nam, tư vấn đầu tư và quản lý tiền cho người khác là các hoạt động cần giấy phép theo pháp
luật chứng khoán, và dữ liệu của sở giao dịch có điều khoản về việc phân phối lại. Khóa học này là
giáo dục về phương pháp, không phải tư vấn pháp lý, thuế hay đầu tư; hãy hỏi luật sư có chuyên
môn trước khi cung cấp một sản phẩm. Kết quả mô phỏng và giao dịch giấy không phải là thực thi thật.

Làm bài tập: `vietquant learn exercise product_compliance`.
