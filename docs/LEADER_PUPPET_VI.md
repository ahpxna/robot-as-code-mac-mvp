# Mô hình điều khiển bằng tay (puppet): linh kiện, lắp ráp, nguyên lý

Đây là một mô hình nhỏ bằng nửa thân trên của robot. Bạn cầm tay di chuyển nó, mỗi khớp báo góc của mình về máy
tính, robot làm theo. Làm mẫu vài lần thì máy học thành một động tác, rồi ghép các động tác lại với nhau.

> **Tình trạng:** phần mềm đã chạy trọn đường đi bằng servo *giả lập* nói đúng từng byte như servo thật. Chưa có servo
> thật nào được cắm vào. Đã có [bộ file in 3D và hướng dẫn đặt in](../hardware/PRINT_VI.md) cho puppet và desk. Khung chưa in thử.

## 1. Nguyên lý

### Khớp biết mình quay bao nhiêu độ bằng cách nào

Mỗi khớp là một servo Feetech **STS3215**. Bên trong có động cơ, hộp số bánh răng đồng, mạch điều khiển và một
**encoder từ 12 bit**: một nam châm gắn trên trục ra, một con chip đo hướng từ trường của nam châm đó. Không có
gì cọ vào nhau nên không mòn, và là góc *tuyệt đối*: vừa cấp điện là biết ngay đang ở góc nào.

- 12 bit = 2¹² = **4096 nấc cho đúng MỘT vòng** (không phải 4096 vòng). Một nấc = 360° / 4096 = **0,088°**.
- `góc = số nấc × 360 / 4096`. Ví dụ 1024 → 90°, 2048 → 180°, 3072 → 270°.
- Sau 4095 nó quay về 0. Phần mềm luôn lấy đường ngắn nhất: từ 4090 sang 5 là +11 nấc, không phải −4085.
- Bánh răng có độ rơ ≤ 0,5°, nên độ chính xác thật là khoảng nửa độ, không phải 0,088°.

Với puppet, **động cơ tắt hẳn** (ghi 0 vào thanh ghi 40). Khớp quay bằng tay được, encoder vẫn đo. Cũng con servo đó
bật động cơ lên thì thành khớp của robot thật.

### Tất cả đi chung một dây tín hiệu

Dây servo có 3 lõi: **chân 1 = GND, chân 2 = nguồn, chân 3 = tín hiệu**. Chỉ *một* lõi chở dữ liệu cho mọi servo, hai lõi
kia là điện. Các servo nối đuôi nhau, mỗi con có 2 ổ cắm.

```
Mac ──USB-C── [mạch Bus Servo Adapter] ──3 lõi── servo 1 ──3 lõi── servo 2 ── … ── servo 13
                     │
              nguồn 5 V (giắc 5,5 × 2,1 mm)
```

Một dây mà không loạn là vì **bán song công** (half duplex): mỗi lúc chỉ một bên được nói. Máy tính hỏi, rồi im; đúng con
servo có số ID đó trả lời. Tốc độ 1 triệu bit/giây, 8 bit, 1 stop, không parity. Một lần hỏi góc của servo số 1:

| | Byte (hex) | Nghĩa |
|---|---|---|
| Hỏi | `FF FF 01 04 02 38 02 BE` | mở đầu · ID 1 · dài 4 · lệnh ĐỌC · từ ô 0x38 = 56 (vị trí) · 2 byte · mã kiểm |
| Đáp | `FF FF 01 04 00 00 04 F6` | mở đầu · ID 1 · dài 4 · không lỗi · 0x0400 = 1024 nấc = **90°** · mã kiểm |

Mã kiểm = đảo bit của tổng các byte sau `FF FF`. Sai một bit là gói bị bỏ, robot dùng giá trị cũ; quá 0,2 giây không có
tin mới thì robot đứng yên. Để nhanh, phần mềm hỏi một câu cho cả 13 con (SYNC READ), từng con trả lời lần lượt: tính ra
khoảng 1,3 ms trên dây cho cả bộ, đủ để đọc 100 lần/giây. Servo mới mặc định chờ 500 µs rồi mới đáp; lệnh `set-id` đặt lại về 0.

### Từ góc khớp đến robot

1. **Hiệu chỉnh** (một lần): để puppet ở tư thế chuẩn, máy nhớ số nấc của từng khớp làm 0°. Sau đó bạn đẩy từng khớp
   theo chiều dương để máy biết servo lắp xuôi hay ngược. Vì vậy lắp servo ở góc nào cũng được.
2. **Tay:** khớp puppet giống hệt khớp robot nên góc chép thẳng 1:1. Puppet dài ngắn không quan trọng.
3. **Vị trí đứng:** puppet đứng trên một đế trượt, nối với bàn bằng cánh tay phẳng 3 khớp. Từ 3 góc đó tính ra đế ở đâu,
   quay hướng nào. 1 cm trên bàn = 5 cm của robot. Đây là cách dạy đi vòng tròn, xương cá.
4. **Thăng bằng:** chân puppet không có và cũng không cần. Robot tự bước và tự giữ thăng bằng, vì tay người không cảm được
   lúc nào nó sắp ngã.

## 2. Linh kiện

Giá là giá niêm yết xem ngày 24/12/2026, chưa gồm ship và thuế, có thể đã đổi.

| Linh kiện | Số lượng | Giá/cái | Để làm gì |
|---|---|---|---|
| Servo STS3215 **7,4 V** (mã C001 / C044 / C046) | 13 | ≈ $14–24 | 13 khớp |
| Waveshare Bus Servo Adapter (A) | 1 | ≈ $11 | đổi USB ↔ dây tín hiệu, cấp điện cho servo |
| Nguồn 5 V, giắc 5,5 × 2,1 mm | 1 | ≈ $10 | nuôi servo; USB không đủ |
| Cáp USB-C **có truyền dữ liệu** | 1 | ≈ $4 | nối Mac |
| Kẹp bàn | 1–2 | $5–9 cả bộ | giữ gốc cánh tay phẳng |
| Nhựa PLA+, vít M2×6 và M3×6 | – | – | khung; servo thường kèm vít và mặt bích, kiểm tra khi mua |

Tổng cho đủ 13 khớp: khoảng **$205–336**, chưa gồm kẹp bàn, nhựa và vít.

Servo STS3215 (theo datasheet bản 7,4 V 1:345): 45,2 × 24,7 × 35 mm, 55 g, điện áp 4–7,4 V, trục 25 răng, đầu cắm 5264-3P,
dây kèm 15 cm. Ở 6 V: kẹt cứng thì đẩy 16,5 kg·cm và ăn 2 A; đứng yên chỉ 6 mA.

**Chọn tỉ số truyền.** Số nhỏ thì tay đẩy nhẹ, số lớn thì tự giữ được trọng lượng. SO-101 cũng trộn ba loại vì lý do đó.
Cách chia dưới đây suy ra từ SO-101, chưa thử trên puppet:

| Mã | Tỉ số | Khớp | Số lượng |
|---|---|---|---|
| C001 | 1:345 | vai trước–sau, vai dang (gánh cả cánh tay) | 4 |
| C044 | 1:191 | xoay bắp tay, khuỷu | 4 |
| C046 | 1:147 | cò, eo, 3 khớp trên bàn (không gánh nặng) | 5 |

**Đừng mua nhầm:** bản **12 V** (C047, hoặc ST3215 của Waveshare) không dùng chung nguồn 5 V được. Mọi servo trên một dây phải
cùng điện áp. Mạch adapter ghi 9–12,6 V nhưng tài liệu của hãng nói cấp 5–8,4 V cũng chạy, và nguồn phải đúng điện áp servo.

### Mua theo từng bước, không mua hết một lần

| Bước | Mua thêm | Cộng dồn khoảng | Được gì |
|---|---|---|---|
| 1 | 1 servo + adapter + nguồn + cáp | $38–48 | thấy góc nhảy trên màn hình; biết chắc phần mềm nói được với servo thật |
| 2 | 4 servo (đủ tay phải + cò) | $94–144 | dạy đấm tay phải, dạy gắp |
| 3 | 3 servo (bàn trượt) | $135–216 | dạy đi vòng tròn, xương cá |
| 4 | 5 servo (tay trái + eo) | $205–336 | đủ bộ, đấm hai tay |

Chưa lắp đủ thì thêm `#` trước các dòng khớp chưa có trong `leaders/puppet.yaml` rồi hiệu chỉnh lại; phần còn lại vẫn chạy.
Riêng 3 khớp trên bàn phải có đủ cả ba.

## 3. Lắp ráp

### Bước A: đánh số từng servo (làm trước khi lắp)

Servo mới ra lò con nào cũng là ID 1. Cắm hai con cùng ID thì chúng trả lời đè lên nhau. Vì vậy cắm **từng con một**:

1. Adapter: gạt jumper sang **B** (USB). Cắm servo vào adapter, rồi nguồn 5 V, rồi USB.
2. `python -m robotcode.teach set-id 1`, dán nhãn "1" lên servo. **Rút nguồn**, đổi con khác, làm với số 2, 3 … 13.
3. Nối hết lại thành chuỗi: `python -m robotcode.teach scan` phải thấy đủ 13 con.

| ID | Khớp | Chiều dương |
|---|---|---|
| 1 / 6 | vai trước–sau (phải / trái) | giơ tay ra trước |
| 2 / 7 | vai dang | dang tay ra ngoài |
| 3 / 8 | xoay bắp tay | gập khuỷu 90° rồi xoay cẳng tay ra ngoài |
| 4 / 9 | khuỷu | gập khuỷu |
| 5 | cò (tay phải) | bóp cò |
| 10 | eo | quay ngực sang trái |
| 11, 12, 13 | gốc bàn, giữa cánh tay bàn, dưới đế | quay sang trái |

### Bước B: khung

Mỗi khớp là *thân servo gắn vào khúc này, mặt bích (horn) gắn vào khúc kia*. Xem [file STL, STEP, số lượng và thứ tự lắp](../hardware/PRINT_VI.md).

1. **Đế trượt:** một chân Ø170 mm lót băng trượt, bắt bằng hai M3×14 vào đầu thanh thứ hai ngay dưới #13. Chân chịu tải lên mặt bàn; tấm 12 × 12 cm phía trên quay theo #13. Chừa thông bốn lỗ đưa tua vít qua chân.
2. **Cánh tay bàn:** hai thanh, khoảng cách **tâm trục – tâm trục đúng 150 mm** (nếu khác, sửa `table.links`). Servo 11 gắn trên giá nâng có bệ ngoài bắt hai M5 xuống bàn, hoặc kẹp tại bệ nếu mép bàn đủ chỗ trượt. Servo 12 ở giữa, 13 ở đầu thanh thứ hai. Cả ba trục thẳng đứng.
3. **Eo:** servo 10 trên đế, trục thẳng đứng, đỡ tấm ngực.
4. **Vai:** servo 1 (trục nằm ngang, hướng trái–phải) → servo 2 (trục hướng trước–sau) → servo 3 (trục dọc theo bắp tay).
   Trục của ba servo nên giao nhau gần một điểm, giống robot.
5. **Khuỷu:** servo 4, trục vuông góc với bắp tay. Bắp tay và cẳng tay dài khoảng 12 cm mỗi đoạn là vừa tay.
6. **Tay cầm:** một cán ở cuối cẳng tay; bên phải có thêm cò gắn servo 5, có dây thun kéo cò về.

In PLA+ với đầu phun 0,4 mm và lớp 0,2 mm. Vít PA2×6 giữ thân servo, M3×6 giữ mặt bích. Dùng đầu vít cao tối đa 1,6 mm ở #11 để chừa đường chân trượt. Khớp nào cũng cắm sẵn dây 3 lõi
trước khi siết, vì siết xong rất khó luồn. Chừa dây chùng ở khớp xoay. Đừng quay một khớp quá một vòng.

### Bước C: hiệu chỉnh và thử

```bash
pip install -e '.[leader]'            # thư viện cổng serial, một lần
python -m robotcode.teach calibrate   # làm theo từng dòng hướng dẫn trên màn hình
python -m robotcode.teach monitor     # xem góc trực tiếp: gập khuỷu 90° thì số khuỷu phải ra khoảng 90
```

Tư thế chuẩn: ngực nhìn thẳng, hai tay buông thẳng xuống, cò nhả, thanh bàn thứ nhất chỉ thẳng tới trước, thanh thứ hai vuông
góc sang trái. Hai servo bị tráo ID thì lệnh này báo ngay con nào vừa động.

## 4. Dạy robot

Hai tay đang bận nên không có nút bấm: **đứng yên khoảng 1 giây → làm động tác → đứng yên**. Máy kêu "bíp" mỗi lần đổi trạng thái.
Lần sau phải bắt đầu từ đúng tư thế cũ, nên đoạn bạn đưa mô hình về chỗ không bị ghi nhầm.

```bash
mjpython -m robotcode.teach mirror                                 # robot làm theo ngay lập tức
python   -m robotcode.teach record dam_thang --parts right waist   # dạy đấm, 5 lần
python   -m robotcode.teach record vong_tron --parts feet          # dạy đi vòng tròn
mjpython -m robotcode.teach grasp  gap_chai                        # dạy robot giúp việc gắp chai
mjpython -m robotcode.teach play   dam_thang                       # robot tự làm lại
python   -m robotcode.teach list
```

Chừa mặt bàn phẳng cho cả chân Ø170 và kéo nhẹ ở sàn đế khi dạy bước. Xem [tọa độ xuất phát và vùng bàn cần chừa](../hardware/PRINT_VI.md#dạy-đi-trên-bàn) để dạy đi vòng, zigzag, shadow boxing và xoay tại chỗ ở tỉ lệ 5.

Chưa có mô hình thật thì thêm `--sim`: một người giả lập (tay run, mỗi lần một nhịp) cầm mô hình giả lập, ví dụ
`mjpython -m robotcode.teach mirror --sim cross` hoặc `mjpython -m robotcode.teach play circle_and_box`.

**Vì sao phải dạy vài lần:** mỗi lần nhanh chậm khác nhau. Máy co giãn thời gian cho các lần khớp nhau rồi lấy trung bình, nên tay
run bớt đi mà cú đấm không bị cùn. Chỗ nào nhanh hơn sức robot thì riêng chỗ đó được làm chậm lại.

**Ghép động tác** là một file trong `motions/`, và động tác ghép lại ghép tiếp được:

```yaml
# motions/circle_and_box.yaml: chân đi vòng tròn, tay đấm một-hai
steps:
  - together:
      - {do: circle}
      - {do: one_two, repeat: 14}
```

`do` = làm một động tác, `steps` = lần lượt, `together` = cùng lúc (chân lấy ở một động tác, tay ở động tác khác). Thêm được
`speed`, `repeat`, `mirror: true` (đổi trái–phải), `pause`.

**Lưu ý:** khi đi theo đường đã dạy, robot đi đúng đường đó chứ không tự né vật cản. Robot giúp việc: thân chạm phải gì thì dừng ngay,
bị chặn (ví dụ tay gắp chạm tường) thì dừng sau 5 giây. Võ sĩ bị kẹt chân quá 10 giây thì bỏ cuộc.

## 5. Robot thật làm theo

Con võ sĩ 47 kg trong mô phỏng **không** làm được bằng servo loại này: chỉ riêng cẳng tay của nó đã nặng 1 kg, còn chân cần động
cơ khớp mạnh gấp nhiều lần (loại quasi-direct-drive, bus CAN). Nên đi từng nấc:

| Phương án | Giá linh kiện | Có sẵn | Dạy được |
|---|---|---|---|
| **A. Tay SO-101** | ≈ $122 (cả cặp tay chủ + tay theo ≈ $230) | bản in 3D, hướng dẫn lắp, cộng đồng lớn | gắp đồ |
| **B. Nửa thân trên để bàn** = in thêm một puppet, bật động cơ | thêm 9–10 servo, ≈ $125–240 | dùng lại bản vẽ và phần mềm của puppet | đấm bao cát nhỏ, gắp nhẹ |
| **C. Võ sĩ đi được** | chưa tra giá | chưa có gì | đấm, di chuyển |

Đề xuất: làm **B**, vì cùng khớp với puppet nên góc chép 1:1, và một bản vẽ dùng cho cả hai. Nếu ưu tiên gắp đồ và muốn chắc ăn thì
**A**. Phần ra lệnh cho động cơ đã viết cho **B**; A còn cần thêm mô tả khớp của SO-101 vì khớp của nó khác puppet.

### Ra lệnh cho động cơ (`robotcode.real`)

Mới chạy với servo **giả lập**, chưa chạy với servo thật. Làm đúng thứ tự này khi có đồ:

```bash
python -m robotcode.real nudge 1            # thử 1 servo để rời trên bàn: quay 10° rồi về, lực 20 %
python -m robotcode.real setup              # một lần sau khi lắp: đặt điểm giữa, chiều quay, giới hạn góc
python -m robotcode.real play one_two       # làm động tác đã dạy
python -m robotcode.real mirror --port <cổng robot> --puppet-port <cổng puppet>    # làm theo tay bạn trực tiếp
```

Thêm `--sim` vào `nudge 1`, `play one_two`, hoặc dùng `mirror --sim cross`, để chạy thử không cần phần cứng.
Khớp, tốc độ và lực nằm trong `followers/desk.yaml`. Chưa lắp đủ thì thêm `#` trước khớp chưa có rồi chạy lại `setup`.

Robot tự tắt hết động cơ khi: một khớp lệch mục tiêu quá 25° (bị chặn), servo không trả lời, quá 60 °C, sai điện áp, servo báo
lỗi, bấm Ctrl+C hoặc đóng Terminal. Khi tắt, **tay sẽ rơi xuống**. Nó không biết hai tay sắp chạm nhau hay chạm bàn: nó chỉ dừng
sau khi đã bị chặn. Tốc độ đặt 150°/s nên cú đấm thật chậm hơn nhiều so với mô phỏng.

### An toàn khi bật động cơ

- Mỗi servo kẹt cứng ăn khoảng 2 A. 10 con cùng kẹt là 20 A: cần nguồn riêng, cầu chì, **công tắc ngắt nguồn trong tầm tay**.
- Servo **giữ nguyên lệnh cuối** nếu máy tính treo hoặc tuột cáp USB. Khi đó chỉ công tắc ngắt nguồn mới dừng được nó.
- Giới hạn lực (`torque` trong `followers/desk.yaml`) để thấp lúc thử; tránh xa mặt và ngón tay khỏi khớp.
- Chỉ cắm hoặc rút dây servo khi đã ngắt nguồn.

## 6. Cần bạn quyết để đi tiếp

1. Ngân sách, và mua từ nước nào (để tra đúng chỗ bán và giá ship).
2. Có máy in 3D không, hay phải đặt in? Khổ in bao nhiêu?
3. Robot thật đầu tiên: **A**, **B**, hay chỉ làm puppet điều khiển robot trong mô phỏng trước?

## Nguồn

- Datasheet STS3215 (kích thước, dòng, chân cắm, giao thức, encoder): <https://core-electronics.com.au/attachments/uploads/sts3215-smart-servo-datasheet-translated.pdf>
- Bảng thanh ghi: <https://docs.waveshare.com/Memory_Map_Explanation/ST_Servo_Memory_Map_Explanation>
- Mạch adapter: <https://docs.waveshare.com/Bus_Servo_Adapter_A>
- Giá, cách chọn tỉ số truyền, thông số in: <https://github.com/TheRobotStudio/SO-ARM100>; các bước lắp SO-101: <https://github.com/huggingface/lerobot>
- Giá lẻ: [C001](https://files.seeedstudio.com/Bazaar/product_pdf/108090023.pdf), [C044](https://files.seeedstudio.com/Bazaar/product_pdf/101090141.pdf), [openelab](https://openelab.io/products/feetech-sts3215-c044-servo-7)
