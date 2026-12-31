# In và lắp khung STS3215

Chọn **puppet** nếu muốn cầm tay điều khiển và đo vị trí trên bàn (13 servo), hoặc **desk** nếu muốn phần thân trên gắn cố định, có tay gắp chạy bằng mô-tơ (10 servo).

- Gửi [STL](stl/) cho chỗ in, đơn vị mm. [STEP từng chi tiết](step/) dùng để sửa thiết kế.
- Mở [cụm puppet](step/puppet_assembly.step) hoặc [cụm desk](step/desk_assembly.step) để xem khớp và thứ tự lắp. Ảnh [puppet trước](preview/puppet_front.png), [puppet sau](preview/puppet_rear.png), [desk trước](preview/desk_front.png), [desk sau](preview/desk_rear.png).
- Chạy `.venv-cad/bin/python hardware/frame.py` từ thư mục repo để dựng lại. Cần mẫu servo sẵn ở `build/cad_ref/STS3215_03a.step` hoặc chỉ tới bản đó bằng `--servo-step`. Bản cụm dùng hình servo từ [TheRobotStudio/SO-ARM100](https://github.com/TheRobotStudio/SO-ARM100), theo [Apache 2.0](LICENSE-STS3215.txt).
- Chạy `.venv-cad/bin/python hardware/frame.py --sweep` để kiểm lại chuyển động theo các dải góc trong cấu hình.

## Đặt in

Gửi **`fit_test.stl` trước**. Đặt PLA+, đầu phun 0,4 mm, lớp 0,2 mm, ít nhất 4 thành và 5 lớp đáy/nóc. Dùng nhựa cùng loại và cùng máy cho phần còn lại. Kiểm thân STS3215 ngồi sát bốn mặt kê vít, vít M2 đi qua lỗ mà không ép lệch thân, mặt bích và vít M3 nằm phẳng. Mặc định chừa 0,35 mm mỗi bên ở phần hốc ôm vỏ. Nếu cần nới, dựng lại bằng `--clearance` (mm) rồi in lại mẫu thử trước khi đặt tất cả.

STL đã xoay sẵn. Giữ trục Z của file hướng lên và cho mặt thấp nhất xuống bàn in. Với giá vai, bắp tay và cẳng tay, dùng ít nhất 5 thành và in đặc như giả thiết tính tải bên dưới. Gam trong bảng tính cho **một** chi tiết, theo thể tích CAD và mật độ PLA+ 1,24 g/cm³. Các chi tiết in thưa tạm tính 65% thể tích sau khi cộng thành, đáy và nóc. Nhờ xưởng báo lại khối lượng nhựa và support sau khi slice. Các dòng trái/phải cần một STL của mỗi bên.

| STL | Puppet | Desk | Mặt đặt | Support | Infill | g/cái | Vít tại phần lắp |
|---|---:|---:|---|---|---:|---:|---|
| `fit_test` | 1 | 1 | đế mẫu | không | 40% | 5 | thử M2×6, M3×6 |
| `desk_base` | 0 | 1 | mặt đáy | dưới bệ trên | 35% | 180 | M5 gắn bàn, M2 cho #10 |
| `waist_to_slider` | 1 | 0 | mặt đĩa vuông | giá #10 nếu slicer báo | 40% | 66 | 4 M5×20, M2 cho #10 |
| `waist_horn` | 1 | 1 | mặt lắp horn | dưới vách nhô | 45% | 15 | M3 vào horn #10 và 4 M3×22 với sống lưng |
| `spine` | 1 | 1 | mặt lớn | không | 40% | 35 | ghép dưới và 4 M3×22 ghép ngực |
| `chest` | 1 | 1 | lưng vách | dưới gờ ngang | 40% | 123 | 8 M3×45 ghép hai giá vai |
| `shoulder_pitch_mount_r/l` | 1 R + 1 L | 1 R + 1 L | bản vai úp xuống | dưới gờ | 100% | 20 | PA2 cho #1/#6 |
| `shoulder_roll_mount_r/l` | 1 R + 1 L | 1 R + 1 L | mặt ngoài của giá | dưới gờ và đĩa | 100% | 24 | M3 vào horn #1/#6, PA2 cho #2/#7 |
| `shoulder_yaw_mount_r/l` | 1 R + 1 L | 1 R + 1 L | thành dài | dưới gờ và đĩa | 100% | 19 | M3 vào horn #2/#7, PA2 cho #3/#8 |
| `upper_arm_r/l` | 1 R + 1 L | 1 R + 1 L | lưng giá | dưới giá | 100% | 21 | M3 vào horn #3/#8, PA2 cho #4/#9 |
| `forearm_plain` | 1 | 1 | mặt cẳng tay trái | dưới tay cầm | 100% | 49 | M3 vào horn #9 |
| `forearm_trigger` | 1 | 0 | thành cẳng tay phải | dưới giá và cán | 100% | 51 | M3 vào horn #4, PA2 cho #5 |
| `trigger` | 1 | 0 | mặt lắp horn | dưới cần nếu cần | 45% | 3 | M3 vào horn #5 và dây thun |
| `forearm_gripper` | 0 | 1 | thành cẳng tay phải | dưới giá và ngàm | 100% | 42 | M3 vào horn #4, PA2 cho #5 |
| `gripper_finger` | 0 | 1 | mặt lắp horn | dưới ngón nếu cần | 45% | 4 | M3 vào horn #5 |
| `table_link_150` | 2 | 0 | mặt rộng của thanh úp xuống | dưới bậc và giá servo | 45% | 16 | M3 vào horn #11/#12, PA2 cho #12/#13 |
| `table_clamp_mount` | 1 | 0 | đáy bệ | dưới cầu nâng | 40% | 28 | PA2 cho #11, 2 M5 hoặc kẹp bàn |
| `slider_deck` | 1 | 0 | mặt đĩa dưới | dưới sàn | 40% | 58 | M3 vào horn #13, M5 cho bệ eo |
| `slider_foot` | 1 | 0 | mặt tròn Ø170, cao 70 mm cả trụ | dưới gờ ngang nếu cần | 35% | 151 | 2 M3×14 qua thanh thứ hai vào lỗ mồi |
| `adapter_base` | 1 | 1 | đáy | không | 30% | 11 | 4 M3×8 cho nắp |
| `adapter_lid` | 1 | 1 | mặt nắp | không | 30% | 5 | dùng chung vít của hộp |

Tạm tính khoảng **0,80 kg cho puppet** hoặc **0,64 kg cho desk**, gồm một mẫu thử, chưa tính support. Chi tiết dài nhất là thanh bàn **174,8 × 53,0 × 15,0 mm**. Hai STL cẳng tay phải đã xoay chéo. Mọi chiều của 25 STL đều trong 175 mm để dư chỗ trên bàn in 180 mm.

Diện tích phẳng áp bàn in theo CAD là 774 mm² mỗi giá vai ngang, 1.292 mm² mỗi giá nâng vai, 365 mm² mỗi chi tiết horn eo, cò và ngón gắp, 2.173 mm² mỗi thanh bàn. Kiểm lớp đầu trong slicer. Tránh support trong lỗ vít nếu phần nhô có thể tự bắc cầu. Lấy hết support khỏi hốc, lỗ đưa tua vít và rãnh dây trước khi ráp.

## Lắp theo ID

1. **Thử lỗ trước.** Dùng bốn PA2×6 hoặc vít lưng đúng loại theo servo, bốn M3×6 cho mỗi horn và vít giữa đi kèm servo. Thử chiều dài trên mẫu in. Chuẩn bị tua vít thân thẳng Ø4,7 mm trở xuống cho PA2, đầu phù hợp với vít giữa và đầu lục giác cho M3. Lỗ bắt bàn và đế là Ø5,3 mm. Chiều dài vít M5 bắt bàn phụ thuộc độ dày mặt bàn. Vít M3 ghép sống lưng, ngực và giá vai dùng đai ốc với long đền.
2. **Thanh bàn puppet.** Bắt #11 vào giá khi còn đưa được tua vít từ dưới. Dùng PA2×6 đầu cao tối đa 1,6 mm để đầu vít nằm trên đường đi của chân. Cố định bệ ngoài bằng hai M5 qua lỗ Ø5,3 mm. Có thể dùng kẹp C/F ở bệ ngoài nếu mép bàn đủ chỗ cho đường đi bên dưới. Bắt #12 vào thanh thứ nhất. Bắt chân trượt vào đầu xa của thanh thứ hai trước khi gắn #13, dùng hai M3×14 đầu trụ Ø5,4 mm, cao tối đa 2,8 mm, trong hai hốc Ø5,6 mm. Bắt bốn vít lưng #13 từ dưới qua bốn lỗ dẫn Ø5,2 mm trên chân. Nối đầu đĩa thanh thứ nhất vào horn #11, rồi nối thanh thứ hai vào horn #12. Hai trục liên tiếp cách nhau 150 mm theo mặt bàn và 33 mm theo chiều cao.
3. **Sàn puppet.** Siết bốn vít và vít giữa của horn #13 từ phía trên `slider_deck` khi sàn còn trống. Bắt #10 vào `waist_to_slider` khi tấm còn rời, sau đó bắt tấm xuống sàn bằng bốn M5×20. Chân trượt chịu tải dưới #13 và đi theo thanh thứ hai. Sàn 120 × 120 mm quay phía trên chân khi đổi hướng ngực. Dán một lớp băng trượt UHMW hoặc PTFE mỏng, phẳng, phủ mặt đáy tới cách mép tối đa 1 mm. Chừa thông cả bốn lỗ tua vít. Kê bệ #11 thêm đúng độ dày lớp dán để giữ hai thanh nằm ngang. Cầm sàn thấp để kéo khi dạy đi.
4. **Đế desk.** Bắt #10 khi còn đưa được tua vít từ dưới. Sau đó mới kẹp mép `desk_base` hoặc bắt vít M5 xuống bàn. Cố định đế trước khi cấp điện.
5. **Eo và ngực.** Siết horn và vít giữa #10 vào `waist_horn` trước khi lắp sống lưng, rồi ghép ngực. Gắn #1 và #6 vào hai giá vai trước khi bắt giá lên ngực bằng M3×45. Ba đường trục vai mỗi bên giao gần một điểm. Khoảng cách từ trục nâng vai tới trục khuỷu theo chiều dài tay là 120 mm. Từ khuỷu tới bản lề đầu cẳng tay phải cũng 120 mm.
6. **Hai tay.** Nhìn theo người máy, thứ tự bên phải là #1, #2, #3, #4, #5. Bên trái là #6, #7, #8, #9. Siết horn và vít giữa của servo trước vào khâu tiếp theo rồi mới lắp servo lên khâu đó. Lắp `forearm_plain` bên trái. Bên phải dùng `forearm_trigger` và `trigger` cho puppet, hoặc `forearm_gripper` và `gripper_finger` cho desk. Bắt #5 vào giá trước khi lắp cò hoặc ngón. Puppet móc dây thun giữa lỗ cò và lỗ gần đầu cán. Desk đặt ngón sao cho nó hướng về ngàm cố định khi đóng. Kiểm hướng chạy bằng tay trước khi cấp điện.
7. **Dây.** Cắm dây ba lõi trước khi siết từng servo. Đi dây theo miệng hở giữa hai thanh kê, giữ bằng dây rút tại rãnh hoặc lỗ luồn ở sống lưng, cẳng tay và hai thanh bàn. Đặt một vòng chùng ở mỗi khớp về phía đối diện mặt horn. Với #10 và #13, đi dây ra cạnh giá rồi vòng qua trục ở bên ngoài, tránh luồn qua giữa đĩa. Cho hai tay và đế đi chậm qua dải góc cấu hình khi tắt mô-tơ. Chỉnh lại vòng dây nếu nó căng, đè lên dây thun hoặc vào khe giữa hai khâu. Giữ đầu dây ở thân hoặc chân đế để lực kéo không vào giắc.
8. **Hộp adapter.** Tách hộp khỏi phần đế trượt. Đặt bo vào giữa hai gờ cách điện và luồn giắc qua hai đầu hở. Dùng đệm cách điện mỏng ở các điểm tì mép nếu cần giữ bo khỏi trượt. Kiểm kích thước PCB, chiều cao linh kiện và chỗ cắm dây trước khi in. Mặc định dành cho PCB Waveshare Bus Servo Adapter (A) 42 × 33 mm. Nếu bo m đo khác, truyền `--pcb-width` và `--pcb-depth` theo mm. [Kích thước Waveshare](https://docs.waveshare.com/Bus_Servo_Adapter_A)

## Dạy đi trên bàn

Ở tư thế hiệu chỉnh, thanh #11 hướng thẳng vào bàn, thanh #12 quay trái 90° và ngực nhìn cùng hướng với thanh đầu. Ba góc tuyệt đối lần lượt là 0°, 90° và −90°. Lấy trục #11 làm gốc, tính `x` về phía trước, `y` về bên trái. Để bắt đầu `circle`, `circle_and_box`, `zigzag` hay xoay tại chỗ, đặt tâm #13 ở `x = 104 mm`, `y = 248 mm`, ngực nhìn lệch phải 58° so với hướng `x`. Với `shadow_boxing`, dùng `x = 102 mm`, `y = 270 mm` và ngực lệch phải 90°.

Để chạy cả bộ bài đã kiểm, chừa mặt bàn phẳng từ `x = −130…355 mm`, `y = −70…375 mm` tính cả chân trượt Ø170. Đặt #11 đủ xa mép bàn để còn mặt tì ở phía phải (70 mm) và phía sau (130 mm). Giữ đầu vít hoặc hàm kẹp tại bệ ngoài của giá, ngoài đường đi của chân.

Chia quãng đường của robot cho `table.scale = 5` rồi đặt đường đi vào hệ trục trên. Với hai thanh 150 mm, tại điểm `(x, y)` và hướng `ψ`, nghiệm gập trái là `q₂ = 2 acos(hypot(x, y)/300)`, `q₁ = atan2(y, x) − q₂/2`, `q₃ = ψ − q₁ − q₂`. Giữ `q₃` liên tục khi đi vòng. Tính lại vị trí và hướng bằng hàm đọc bàn của puppet cho sai số số học dưới 7×10⁻¹⁶ m và 9×10⁻¹⁶ rad ở tỉ lệ robot. Vòng tròn bài dạy qua 3.232/3.232 mẫu, zigzag qua 808/808, xoay tại chỗ từ −45° tới +45° so với hướng xuất phát qua 181/181. Điểm xa nhất cách #11 khoảng 289,4 mm trên bàn.

## Dải góc lắp và hiệu chỉnh

Ngực rộng 168 mm, hai cụm vai được nâng lên 24 mm. Cán cò dạt về phía ngoài cẳng tay phải để có chỗ gập tay qua sống lưng. Cả hai bản giữ hết dải của robot mô phỏng ở eo (−60…60°), hai khớp nâng vai (−60…170°), vai ngang trái và vai ngang phải desk (−20…100°).

| Khớp | Puppet | Desk | Lý do chừa biên |
|---|---|---|---|
| Vai ngang phải | −16…100° | −20…100° | Ở −20° với xoay vai −38° và gập khuỷu giữa hành trình, cán cò puppet cấn sống lưng và giá horn eo. |
| Xoay vai phải | −38…90° | −44…90° | Puppet cấn cán cò với sống lưng khi thử −42°. Desk cấn cẳng tay, ngón hoặc #5 với sống lưng và giá horn eo khi thử −48°. |
| Xoay vai trái | −60…90° | −60…90° | Khi thử −64° ở vai ngang −20°, cẳng tay trái chạm sống lưng ở tư thế khuỷu gập. |
| Khuỷu phải | 0…128° | 0…128° | Gập thêm đưa #5 vào giá xoay vai, thấy va ở 139° với vai ở vị trí chuẩn. |
| Khuỷu trái | 0…128° | 0…128° | Cẳng tay chạm giá xoay vai từ 131° với vai ở vị trí chuẩn. |
| Cò / ngàm | 0…28° | 0…38° | Hành trình đóng thiết kế. Hiệu chỉnh điểm đóng với phần lắp thực. |
| #11, #12, #13, góc tuyệt đối | −75…105°, 22…138°, −235…20° | — | #12 chừa biên trước lúc hai thanh thẳng hàng và dành chỗ cho chân khi gập về phía giá #11. Dải #11 và #13 dùng để bố trí dây, cần kiểm dây trên bản lắp. |

## Mẫu motion trong dải góc

Mỗi dòng đếm các khung gốc mà tất cả kênh khớp hiện diện đều nằm trong dải. Với puppet, các khung có `base_x`, `base_y`, `base_yaw` dùng nghiệm ba khớp bàn ở trên. Desk đứng cố định nên chỉ tính các kênh thân trên mà nó điều khiển.

| Motion | Puppet | Desk |
|---|---:|---:|
| `jab` | 67/71 (94,37%) | 67/71 (94,37%) |
| `cross` | 75/79 (94,94%) | 75/79 (94,94%) |
| `one_two` | 266/274 (97,08%) | 266/274 (97,08%) |
| `circle` | 548/548 (100%) | — |
| `zigzag` | 303/303 (100%) | — |
| `circle_and_box` | 4.036/4.148 (97,30%) | 4.036/4.148 (97,30%) |
| `shadow_boxing` | 1.697/1.721 (98,61%) | 1.697/1.721 (98,61%) |
| `pick_bottle` | 667/667 (100%, kênh cò) | 667/667 (100%, kênh ngàm) |

Phần bàn riêng của `circle_and_box` qua 4.148/4.148 mẫu, của `shadow_boxing` qua 1.721/1.721. Phần thân trên chỉ vượt ở khuỷu phải xuống −0,443° và khuỷu trái xuống −0,641° sau lọc. Với `pick_bottle`, bộ đếm chỉ đo tín hiệu đóng/mở chuẩn hóa. Ba kênh tọa độ bàn tay cần điều khiển động học riêng, nên lệnh `robotcode.real play` từ chối motion này.

Dải trong [cấu hình puppet](../leaders/puppet.yaml) dùng để lắp và quét CAD. Puppet đọc góc khi mô-tơ tắt, nên giữ tay và đế trong dải khi dạy. Với [cấu hình desk](../followers/desk.yaml), bộ điều khiển chặn đích trước khi gửi và đổi hai đầu dải theo dấu, điểm zero của từng servo để ghi thanh ghi giới hạn EEPROM khi chạy `setup`. Điểm đóng ngàm còn phụ thuộc góc đóng đã hiệu chỉnh. `play` báo số mẫu vượt theo từng khớp trước khi bật mô-men. Chẳng hạn `play one_two --sim` cắt 4/476 mẫu ở mỗi khuỷu sau khi đổi nhịp phát. `mirror` chặn đích ở desk theo từng mẫu, không hiện thông báo khi chạm biên. Mô phỏng bus đọc lại đúng cả 10 cặp thanh ghi, chặn 20/20 đích ngoài dải và từ chối bật mô-men khi sửa sai một thanh ghi. Sau khi đổi dải trên servo thật, chạy lại `setup` để ghi giới hạn mới.

## Tải tay khi duỗi ngang

Tính khối lượng từ thể tích đặc và trọng tâm từng chi tiết CAD, với **55 g mỗi servo** và tay duỗi ngang, chưa cầm vật. Tay phải puppet là trường hợp nặng nhất. Phần treo ở khớp nâng vai nặng 339,9 g và tạo mô-men tĩnh 361 N·mm. Khuỷu phải chịu 111,1 g và 112 N·mm. Desk tương ứng 332,2 g và 341 N·mm ở vai, 103,4 g và 100 N·mm ở khuỷu. Tay trái mỗi bản nhẹ hơn, khoảng 278,2 g và 224 N·mm ở vai, 49,4 g và 42 N·mm ở khuỷu.

Ba giá vai có tiết diện chịu lực dày hơn, bắp tay và cẳng tay có gân 9 mm. Từ tiết diện CAD đã lấy mẫu, dùng mô-men tĩnh trên trục quán tính yếu nhất và mô-đun đàn hồi giả định 1,5 GPa để ước lượng uốn cho tay phải puppet.

| Chi tiết | Ứng suất uốn (MPa) | Phần võng quy về đầu tay (mm) |
|---|---:|---:|
| Giá nâng vai | 2,62 | 1,69 |
| Giá đưa vai ngang | 4,77 | 0,93 |
| Giá xoay bắp tay | 3,16 | 2,44 |
| Giá khuỷu trên bắp tay | 0,79 | 0,24 |
| Gân cẳng tay | 1,44 | 1,43 |

Tổng ước lượng uốn khoảng 6,7 mm ở đầu tay. Mức ứng suất uốn lớn nhất thấp hơn khoảng 2,5 lần so với mốc tính thử 12 MPa. Mô hình này chỉ tính uốn tĩnh của nhựa. Xoắn, độ rơ horn, lỏng vít, độ bám lớp in, tải động và tải vật gắp cần đo trên bản in.

## Độ ổn định của chân trượt

Tính trọng tâm từ CAD với 55 g mỗi servo, PLA+ 1,24 g/cm³, phần nhựa hữu hiệu 65% và mép tì cách tâm 84 mm. Chân tự chịu toàn bộ tải, bỏ lực đỡ từ tay bàn. Puppet cao 455 mm và nặng 1,23 kg theo giả thiết đó. Qua 1.548 mẫu, mép tì cách trọng tâm chiếu thẳng xuống bàn ít nhất 47,8 mm. Chặn trên độ lệch trọng tâm theo toàn dải tay, eo và hướng thân cho biên ít nhất 41,2 mm. Tính lại với các giá vai, bắp tay và cẳng tay in đặc cho khối lượng 1,32 kg và biên ít nhất 37,7 mm. Cả hai đạt mục tiêu 25 mm.

Với mô hình 1,32 kg, lực đẩy ngang tại vai cao 414 mm để bắt đầu lật nếu chân bị giữ tại chỗ khoảng 1,18–1,21 N ở tư thế bất lợi nhất. Nếu giả sử hệ số ma sát tĩnh 0,15 và ma sát trượt 0,10, cần khoảng 1,95 N để bắt đầu kéo và 1,30 N để kéo đều trên mặt bàn ngang. Tấm dán, mặt bàn, dây và chất lượng in ảnh hưởng đến lực thực tế. Đo trên bản lắp và kéo ở sàn đế khi dạy.

## Kiểm tra trước khi in cả bộ

Đã dựng lại và mở được 27 STEP, kiểm 25 STL kín và đối chiếu cả bốn ảnh xem trước. Bộ file trong repo khớp với bản dựng từ `frame.py`. Kiểm lại 50 đường thân vít và dụng cụ ở giá #11, hai thanh và chân trượt. Tất cả đều thông, gồm bốn đường vào vít lưng #13 xuyên qua chân, hai M3×14 bắt chân và hai đường bắt M5 ở bệ ngoài.

Quét đủ 1.227 tư thế desk và 1.548 tư thế puppet trong các dải trên, không thấy cặp chi tiết nào va chạm. Kiểm thể tích giao nhau ở tư thế trung tính cũng không thấy giao. Quét dùng lưới tam giác lùi 0,12 mm mỗi bề mặt để bỏ qua mặt tì, với bước tối đa 3° khi đổi từng khớp, các tổ hợp đầu dải, nhiều mức gập vai và khuỷu, cùng 160 tư thế lấy mẫu ngẫu nhiên cố định mỗi bản. Kiểm thêm 1.320 tư thế gập sâu mỗi bản và 798 tư thế puppet, 393 tư thế desk lấy từ các đường dạy đều qua.

Dùng mẫu `fit_test` để thử dung sai in và loại vít. Trên bản lắp, kiểm độ rơ, độ trượt, đường đi của dây và độ võng khi duỗi tay. Quét lấy mẫu chỉ kiểm hình học CAD tại các tư thế đã chọn.
