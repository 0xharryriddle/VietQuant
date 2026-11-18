# M00 — AI tools, plugin và ranh giới tin cậy

> **Trạng thái:** research và threat model *đề xuất, từng phần* cho M00-T02/T04; không phải thiết kế đã duyệt, kiểm thử bảo mật, lựa chọn MCP, hay capability đã implement. Bổ sung [AI guidance](../AI_GUIDANCE.md), [security/privacy](../SECURITY_PRIVACY.md) và [data governance](../DATA_GOVERNANCE.md).

## Câu hỏi và giới hạn nghiên cứu

Làm sao để một researcher hoặc builder có thể kết nối AI/tool/plugin với VietQuant mà không nhầm discovery với authorization, không gửi dữ liệu vượt quyền, và không biến kết quả model thành claim được xác minh? Phạm vi là thiết kế trước implementation, không thẩm định an toàn một ứng dụng đã triển khai.

Truy xuất ngày 2026-11-16: một `git ls-remote` kiểm tra tag CPython `v3.11.14` và commit dereference `cd1c3a6342869b7346c1b5c27b8de9c6ef9c4e69`, cùng năm lượt đọc nguồn ngoài thành công; không search; giới hạn đã đặt tối đa tám lượt. URL security MCP `2025-06-18` được yêu cầu nhưng trình trích xuất trả URL `2025-11-25`; phần security bên dưới do đó chỉ được gắn với **bản trả về 2025-11-25**, không suy là quy định của `2025-06-18`. Packaging entry-points là trang `latest` đọc tại thời điểm này, không phải bản bất biến; trước khi chọn cơ chế cần kiểm tra lại revision/version phù hợp. Ledger và quote nằm ở [evidence ledger](evidence/2026-11-16-m00-ai-plugin-security-ledger.json).

## Bằng chứng đã đọc

1. MCP tools bản `2025-06-18` mô tả `tools/list`, `tools/call`, input schema, output schema tùy chọn và quy định client phải xem annotations là không đáng tin nếu server không đáng tin.[1] Trang đó nói client **SHOULD** validate kết quả khi có output schema; schema không tự chứng minh quyền, nội dung đúng hay đã được review.[1]
2. Tài liệu security trả về của MCP bản `2025-11-25` mô tả các điều kiện của confused-deputy/OAuth proxy và yêu cầu per-client consent trong bối cảnh đó; nó cũng nêu server không được nhận token không được phát hành cho chính server.[2] Các điều kiện này chỉ áp dụng nếu VietQuant chọn và triển khai đúng loại flow tương ứng; chưa có OAuth provider hay transport được chọn.
3. Python entry-points cho phép distribution khai báo component để consumer khám phá; khi nhiều distribution dùng cùng name, consumer quyết định cách xử lý xung đột.[3] CPython tại commit đã pin hiện thực `EntryPoint.load()` bằng `import_module(...)` rồi truy xuất thuộc tính.[4] **Suy luận:** load plugin Python có thể chạy code của module trong process; đọc metadata không phải bằng chứng code an toàn hay được sandbox.
4. Root `LICENSE` CPython pin trên ghi Python software/documentation theo PSF License Version 2 và lưu ý một số software tích hợp có license khác.[5] Đây là thông tin của reference, không phải lựa chọn license của VietQuant và không xác nhận license mọi dependency/dataset.

Không có source nào ở đây chứng minh VietQuant tương thích MCP, an toàn trước prompt injection, bảo vệ token, hỗ trợ mọi plugin hay có chất lượng model cụ thể.

## Luồng đề xuất để thảo luận

```text
user / researcher / builder
       │ chọn workflow và cấp quyền cụ thể
       ▼
client / application ──► capability broker + policy + audit
       │                              │
       │                     (kiểm tra trước side effect)
       │                              ├──► local research / simulation capability
       │                              ├──► data adapter / storage + rights
       │                              └──► optional AI provider / tool transport
       │
       └──► optional plugin: metadata discovery → trust decision → load / execute

untrusted documents, plugin metadata và tool outputs ──► data, không phải authority
```

Đây là sơ đồ khái niệm chưa chốt process/deployment, không bắt mọi user dùng AI. Một transport có thể là MCP hoặc cách khác; app/library/AI cần cùng enforcement của quyền/capability khi gọi chức năng tương đương. Nếu quyền không được biết hoặc thiếu, yêu cầu nhạy cảm phải dừng **trước** I/O/egress/side effect tương ứng.

### Các lựa chọn chưa quyết định

| Lựa chọn | Giá trị cần đánh giá | Giới hạn và đối chứng |
|---|---|---|
| Interface nội bộ typed + adapter transport | Tách domain contract với client; app/library không bắt buộc dùng AI. | Phải chứng minh parity enforcement và version compatibility; adapter không được có quyền rộng hơn broker. |
| MCP như một adapter | Có cơ chế discovery/call và schema theo phiên bản đã chọn.[1] | Protocol không phải policy engine; cần ràng principal, data rights và model/provider; không coi annotation bên ngoài là authority. |
| Plugin trusted cùng process | Tích hợp đơn giản khi user chủ động tin cậy code. | Python import có side effects; không gọi đây là sandbox, không mặc định an toàn chỉ vì metadata hoặc chữ ký. |
| Plugin cách ly bằng OS/process | Có thể giảm blast radius **nếu** chính sách cách ly và test OS thực sự hữu hiệu. | Process riêng không tự bảo đảm cô lập filesystem/network/credentials. Chi phí, platform, IPC, limits và residual risk chưa đo. |

Chưa chọn provider/model, transport, plugin mechanism, sandbox, storage hay release scope. Không suy một tập dữ liệu user cung cấp là dự án có quyền lưu, chia sẻ hay gửi ra ngoài.

## Threat model sơ bộ cho thiết kế tương lai

**Trạng thái:** toàn bộ controls trong bảng là `planned`, không được xem là deployed hay đã kiểm thử. Owner kỹ thuật/kiểm thử/duyệt data rights cho từng hạng mục **chưa chỉ định**. Đây là mô hình của luồng ứng viên ở trên, không phải mô hình kiến trúc đã triển khai; cần hoàn thiện STRIDE cho từng boundary sau khi component/deployment được chọn.

| Tài sản và mất mát | Boundary / điều kiện | Đường rủi ro | Control đề xuất và phép thử phân biệt |
|---|---|---|---|
| Dataset riêng — disclosure | Data adapter → model provider, user cho quyền đọc nhưng chưa cho gửi ngoài. | Model/tool yêu cầu đưa raw data ra provider hoặc kết quả/log chứa dữ liệu không được chia sẻ. | **Mitigate / planned:** policy kiểm tra nguồn, version, mục đích, provider và thao tác trước egress. Test dùng sender spy: thiếu hoặc sai quyền phải deny và **0 lần gửi**; cấu hình đúng được phép chỉ gửi phạm vi đã duyệt. |
| Credential — disclosure | Plugin/AI tool nhận config hoặc có quyền chạy code cùng process. | Code plugin hay output đọc nhầm secrets hoặc in vào log. | **Mitigate / planned:** không cung cấp credential ngoài nhu cầu; tách thực thi theo trust profile có cơ chế OS enforcement nếu claim isolation; canary kiểm tra stdout/stderr/artifact và thử filesystem/network không được cấp. Không gọi in-process untrusted là sandbox. |
| Quyền action — fraud | Tool request → dispatcher; output model hoặc tài liệu ngoài không có quyền cấp approval. | Tool gọi `export`/side effect ngoài scope hoặc đổi arguments sau approval. | **Mitigate / planned:** policy ngoài model; approval host-recorded ràng principal, action, exact request/data version, scope, expiry, một lần; test đổi payload, principal, expiry và replay phải fail trước side effect. Không cho live-order trong scope hiện tại. |
| Nội dung research — corruption | Tài liệu/tool output → model → báo cáo. | Instruction ẩn trong nội dung khiến model bỏ qua policy hoặc citation trỏ nguồn không hỗ trợ claim. | **Mitigate / planned:** phân biệt dữ liệu/authority, kiểm tra schema, source/version/đoạn và human review; thử nguồn mâu thuẫn, trích dẫn đúng hình thức nhưng sai nội dung và injection; không bảo đảm loại bỏ mọi injection. |
| Audit/approval — corruption | Client/plugin → audit/record store chưa xác định. | Thiếu record về deny, actor hoặc thay đổi policy khiến không thể điều tra. | **Mitigate / planned:** audit event tối thiểu, redaction và khả năng phát hiện sửa; test sửa/xóa record theo quyền thấp phải bị từ chối hoặc phát hiện. Storage, retention và ranh giới tin cậy còn phải thiết kế. |
| Availability — unavailability | Tool/adapter nhận request hay stream từ input không tin cậy. | Payload lớn, vòng lặp tool, timeout hoặc retry gây cạn tài nguyên. | **Mitigate / planned:** giới hạn time, bytes, số bước/tool/retry theo run; test vượt giới hạn trả lỗi có cấu trúc và không tiếp tục side effect. Giá trị budget còn chưa chọn. |

Các trường hợp trên là hypothesis có thể kiểm thử, không phải kết quả scanner/pentest. Chưa có chấp thuận hay đánh giá rủi ro residual; các trạng thái `unknown`/`unsupported` cần được thể hiện thay vì âm thầm downgrade.

## Từ research sang gate milestone

- **M02-T02/T03:** phân biệt discovery metadata với permission, xử lý duplicate/version không tương thích; thử plugin lỗi hoặc xung đột, và chỉ claim isolation sau OS-level test có oracle độc lập.
- **M03-T06/M11-T01:** kiểm tra quyền theo operation và source/version/user, nhất là cache, derivation, export, training và AI egress. Điều khoản user-supplied và quyền dự án phân phối là hai chủ thể khác nhau.
- **M10-T01–T06:** capability + structured errors, request-bound approvals, data/model/provider policy, evidence cho citation và held-out evaluation; các ca deny phải quan sát không có side effect, không chỉ quan sát thông báo lỗi.
- **M07-T04/M10-T06:** replay/paper/shadow và AI path không cấp live-order, kể cả có config/credential giả; thử public entrypoint, direct dispatch và plugin qua các API được kiểm soát.

Đây là test design, **không có test nào đã chạy cho các capability nêu trên**. Trước code từng subsystem vẫn cần spec, plan và gate tương ứng; không tự mở M02/M03/M07/M10.

## Quyết định và bằng chứng còn thiếu

Còn phải xác định actor, deployment, contract/capability, quyền dữ liệu, transport và version, model/provider, principal/approval store, plugin trust profile, security ownership, retention/deletion, isolation mechanism và evaluation dataset có quyền. Cần review độc lập và test thực tế trên các đường sử dụng trước khi gọi là an toàn; chưa chọn threshold, chưa có benchmark hay integration.

## Sources

[1] https://modelcontextprotocol.io/specification/2025-06-18/server/tools
    > "For trust & safety and security, clients **MUST** consider tool annotations to be untrusted unless they come from trusted servers."
    > "Clients **SHOULD** validate structured results against this schema."
[2] https://modelcontextprotocol.io/docs/2025-11-25/tutorials/security/security_best_practices
    > "MCP servers **MUST NOT** accept any tokens that were not explicitly issued for the MCP server."
    > "To prevent confused deputy attacks, MCP proxy servers **MUST** implement per-client consent and proper security controls as detailed below."
[3] https://packaging.python.org/en/latest/specifications/entry-points
    > "If different distributions provide the same name, the consumer decides how to handle such conflicts."
    > "*Entry points* are a mechanism for an installed distribution to advertise components it provides to be discovered and used by other code."
[4] https://raw.githubusercontent.com/python/cpython/cd1c3a6342869b7346c1b5c27b8de9c6ef9c4e69/Lib/importlib/metadata/__init__.py
    > "Load the entry point from its definition. If only a module"
    > "module = import_module(match.group('module'))
        attrs = filter(None, (match.group('attr') or '').split('.'))
        return functools.reduce(getattr, attrs, module)"
[5] https://raw.githubusercontent.com/python/cpython/cd1c3a6342869b7346c1b5c27b8de9c6ef9c4e69/LICENSE
    > "Python software and documentation are licensed under the Python Software Foundation License Version 2."
    > "Some software incorporated into Python is under different licenses."
