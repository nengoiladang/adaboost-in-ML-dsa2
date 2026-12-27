# Thử nghiệm AdaBoost trong phân loại nhị phân

Dự án cài đặt hai phiên bản AdaBoost bằng Python và NumPy, kiểm tra từng vòng trên tám điểm của [bài giảng Multiplicative Weights, trang 23–25](https://www.cs.princeton.edu/courses/archive/spring26/cos226/lectures/99MultiplicativeWeights.pdf#page=23), rồi so sánh trên Banknote Authentication và Ionosphere.

**[Đọc báo cáo PDF](report.pdf)** · [Mã LaTeX](report.tex) · [Bảng kết quả](results/summary.csv) · [Mã thuật toán](adaboost.py)

## Chạy thí nghiệm

Giải nén toàn bộ dự án nếu dùng tệp ZIP. Mở terminal trong thư mục chứa `experiment.py` và `requirements.txt`. Cấu hình đã chạy là Python 3.13.7, NumPy 2.3.3, scikit-learn 1.7.2 và Matplotlib 3.10.7. Dữ liệu đã có sẵn. Sau khi cài thư viện, chương trình chạy ngoại tuyến và không cần GPU.

### Windows PowerShell

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m unittest -v
.\.venv\Scripts\python.exe experiment.py
```

### Linux hoặc macOS

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m unittest -v
.venv/bin/python experiment.py
```

Nếu môi trường đang dùng đã có đủ thư viện, chỉ cần chạy `python experiment.py`. Lệnh này in kết quả của một cây và các tổ hợp 101 cây, đồng thời tạo lại năm tệp trong `results/`. Chạy `python -m unittest -v` để kiểm tra riêng 8 trường hợp.

## Biên dịch báo cáo

Bản PDF đã được biên dịch sẵn. Muốn biên dịch lại, chạy **một** trong hai cách dưới đây từ thư mục gốc. Giữ nguyên hai hình `results/curves.png` và `results/demo.png` hoặc chạy lại thí nghiệm để tạo chúng.

**Tectonic** (đã dùng cho bản PDF đi kèm)

```bash
tectonic report.tex
```

**XeLaTeX** với TeX Live có các phông TeX Gyre Termes và Latin Modern

```bash
xelatex report.tex
xelatex report.tex
```

Trên Overleaf, đặt `report.tex` ở thư mục gốc, tải kèm thư mục `results/` và chọn XeLaTeX. Danh sách tham khảo đã nằm trong tệp LaTeX. Các bảng số và phần nhận xét mô tả lần chạy đi kèm. Nếu thay đổi cấu hình, hãy cập nhật chúng từ CSV trước khi biên dịch lại.

## Cách đọc kết quả

Hai bản tự cài dùng chung bộ tìm cây quyết định một tầng. Với lỗi có trọng số ε, các phương pháp được ký hiệu như sau.

| Tên trong CSV | Cập nhật mẫu sai trước chuẩn hóa | Cách bỏ phiếu |
|---|---|---|
| `lecture` | Nhân 2 theo trang 24 | Mỗi cây một phiếu |
| `standard` | Nhân (1 − ε)/ε | Mỗi cây có trọng số ½ ln((1 − ε)/ε) |
| `uniform` | Dùng lại các cây đã học của `standard` | Mỗi cây một phiếu |
| `sklearn` | `AdaBoostClassifier` với SAMME và tốc độ học 1 | Dùng dự đoán của thư viện với cây sâu 1, tiêu chí Gini |

Chương trình chia dữ liệu thành 5 phần có phân tầng, xáo trộn với `random_state=226`. Mọi mô hình dùng cùng các tập huấn luyện và kiểm tra. Các mốc lẻ từ 1 đến 101 được ghi nhận. Dòng `lecture` ở `T=1` là mốc một cây, chung cho hai bản tự cài. Các giá trị dưới đây là độ chính xác kiểm tra trung bình.

| Phương pháp | Banknote | Ionosphere |
|---|---:|---:|
| Một cây | 84,94% | 79,43% |
| Bản rút gọn, 101 cây | 99,48% | 88,86% |
| Cây của bản chuẩn, phiếu đều, 101 cây | 99,48% | 89,14% |
| AdaBoost chuẩn, 101 cây | **99,55%** | 89,43% |
| scikit-learn, 101 cây | 99,41% | **92,57%** |

![Độ chính xác kiểm tra theo số cây trên Banknote và Ionosphere](results/curves.png)

| Tệp | Nội dung |
|---|---|
| [adaboost.py](adaboost.py) | Cây một tầng, tìm ngưỡng theo lỗi có trọng số, cập nhật và dự đoán từng vòng |
| [experiment.py](experiment.py) | Đọc dữ liệu, chia tập, huấn luyện, tính chỉ số và ghi CSV |
| [figures.py](figures.py) | Vẽ hai hình trong báo cáo bằng Matplotlib |
| [test_adaboost.py](test_adaboost.py) | Kiểm tra trọng số, ngưỡng, điều kiện dừng, dữ liệu và chỉ số |
| [results/demo.csv](results/demo.csv) | Ba vòng của từng bản trên tám điểm. `wrong_ids` là mẫu bị **cây hiện tại** đoán sai. `w1` đến `w8` là trọng số sau chuẩn hóa |
| [results/demo.png](results/demo.png) | Ba ngưỡng của bản rút gọn. Kích thước điểm biểu thị trọng số trước vòng |
| [results/folds.csv](results/folds.csv) | Độ chính xác huấn luyện, độ chính xác kiểm tra, F1 và số đếm TN, FP, FN, TP theo từng lượt |
| [results/summary.csv](results/summary.csv) | Trung bình, độ lệch chuẩn mẫu của độ chính xác kiểm tra và tổng số đếm qua 5 lượt |
| [results/curves.png](results/curves.png) | Đường học của hai bản tự cài và mô hình scikit-learn |

Trong CSV, độ chính xác và F1 được ghi dưới dạng tỉ lệ từ 0 đến 1. TN và TP là số dự đoán đúng cho lớp âm và dương. FP và FN là số dự đoán dương sai và âm sai.

## Đối chiếu với Viblo và GeeksforGeeks

Trang 3 của [báo cáo](report.pdf#page=3) giải thích cách tìm trọng số của cây bằng cách tối thiểu hóa hàm mất mát mũ theo bài Viblo. Ví dụ tám điểm có lỗi vòng đầu bằng 1/4. Bản chuẩn cho cây đó trọng số ½ ln 3 ≈ 0,5493 và nhân trọng số tương đối của mẫu sai với 3. Bản rút gọn của Princeton luôn nhân 2.

Trong ví dụ GeeksforGeeks, hai lớp do `make_classification` sinh ra mang nhãn 0 và 1. Nếu dùng trực tiếp trong `exp(-alpha * y * prediction)`, mẫu có nhãn 0 luôn nhận hệ số 1 trước chuẩn hóa, kể cả khi bị đoán sai. Vì vậy, [experiment.py](experiment.py) mã hóa hai lớp thành −1 và +1 trước khi huấn luyện. Có thể kiểm tra riêng công thức cập nhật và việc từ chối nhãn sai quy ước bằng lệnh sau.

```bash
python -m unittest -v test_adaboost.TestAdaBoost.test_standard_exponential_update test_adaboost.TestAdaBoost.test_invalid_inputs
```

## Nguồn mã, dữ liệu và tài liệu

### Mã nguồn

OpenAI Codex viết mã Python cho dự án dựa trên mô tả thuật toán trong các tài liệu 1–3 bên dưới. Hai bài ở mục 4 và 5 được dùng để đối chiếu sau khi cài đặt.

Hai phiên bản trong `adaboost.py` dùng [NumPy](https://numpy.org/) cho phép tính mảng. [Matplotlib](https://matplotlib.org/) vẽ hình từ kết quả thực nghiệm. Dự án gọi trực tiếp [StratifiedKFold](https://scikit-learn.org/1.7/modules/generated/sklearn.model_selection.StratifiedKFold.html), [AdaBoostClassifier](https://scikit-learn.org/1.7/modules/generated/sklearn.ensemble.AdaBoostClassifier.html) và [DecisionTreeClassifier](https://scikit-learn.org/1.7/modules/generated/sklearn.tree.DecisionTreeClassifier.html) của scikit-learn để chia tập và chạy mô hình đối chiếu. Kiểm thử so sánh chỉ số tự tính với `sklearn.metrics`.

### Dữ liệu

- [lecture.csv](data/lecture.csv) gồm tọa độ và nhãn đọc từ lưới ở [trang 25 của bài giảng](https://www.cs.princeton.edu/courses/archive/spring26/cos226/lectures/99MultiplicativeWeights.pdf#page=25). Thứ tự dòng là quy ước của dự án. Cột cuối ghi 0 cho hình vuông, 1 cho hình tròn. Ba ngưỡng thu được là 1,5 trên x, 4,5 trên x và 3,5 trên y. Ở vòng ba, hai ngưỡng cùng lỗi 4/13. Chương trình ưu tiên cột có chỉ số lớn hơn rồi đến ngưỡng nhỏ hơn.
- [data_banknote_authentication.txt](data/data_banknote_authentication.txt) của V. Lohweg (2012), [Banknote Authentication, UCI](https://doi.org/10.24432/C55P57), [tệp ZIP gốc](https://archive.ics.uci.edu/static/public/267/banknote+authentication.zip). Bốn cột đầu là phương sai, độ lệch, độ nhọn và entropy. Nhãn ở cột cuối là `0` hoặc `1`, lớp dương là `1`. Từ 1.372 dòng còn 1.348 mẫu sau khi bỏ 24 bản trùng.
- [ionosphere.data](data/ionosphere.data) của V. Sigillito, S. Wing, L. Hutton và K. Baker (1989), [Ionosphere, UCI](https://doi.org/10.24432/C5W01B), [tệp ZIP gốc](https://archive.ics.uci.edu/static/public/52/ionosphere.zip). Có 34 cột đặc trưng radar và một cột nhãn. Lớp dương là `g`, lớp âm là `b`. Từ 351 dòng còn 350 mẫu sau khi bỏ 1 bản trùng.

Hai tệp UCI được phân phối nguyên gốc theo giấy phép [Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/). Chương trình chỉ xử lý trong bộ nhớ, giữ lần xuất hiện đầu tiên trước khi chia tập và chuyển nhãn về −1 hoặc +1.

### Tài liệu thuật toán

1. Princeton University, COS 226, Spring 2026. [Multiplicative Weights](https://www.cs.princeton.edu/courses/archive/spring26/cos226/lectures/99MultiplicativeWeights.pdf), trang 23–25. Slide ghi bản quyền Pedro Paredes, dựa trên bộ bài giảng Algorithms của Robert Sedgewick và Kevin Wayne.
2. Y. Freund và R. E. Schapire (1997). [A Decision-Theoretic Generalization of On-Line Learning and an Application to Boosting](https://doi.org/10.1006/jcss.1997.1504). Journal of Computer and System Sciences, 55(1), 119–139.
3. R. E. Schapire (2013). [Explaining AdaBoost](https://www.schapire.net/papers/explaining-adaboost.pdf#page=2). Empirical Inference, 37–52. Hình 1 trình bày công thức AdaBoost nhị phân dùng trong bản chuẩn.
4. Cao Minh Hiếu (02/07/2021). [AdaBoost - Bước đi đầu của Boosting](https://viblo.asia/p/adaboost-buoc-di-dau-cua-boosting-gAm5yrGwKdb). Viblo. Dùng để đối chiếu cách suy ra hệ số bỏ phiếu từ hàm mất mát mũ.
5. GeeksforGeeks (cập nhật 03/09/2025). [Implementing the AdaBoost Algorithm From Scratch](https://www.geeksforgeeks.org/machine-learning/implementing-the-adaboost-algorithm-from-scratch/). Mục 3–5. Dùng để đối chiếu vòng huấn luyện, cách mã hóa nhãn và cách tổng hợp dự đoán.
