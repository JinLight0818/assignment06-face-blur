# Нүүрний цэгүүдийг илрүүлж, бичлэгийн нүүрийг хүрээгээр нь бүдгэрүүлэх

Бичлэгийн кадр бүрд илэрсэн бүх хүний нүүрийг MediaPipe Face Landmarker болон OpenCV YuNet-ийн хосолсон аргаар илрүүлж, магнай, хоёр шанаа, эрүүний гадна хүрээний дотор талд нүүрний хэмжээнд тохирсон Gaussian blur-ээр бүдгэрүүлдэг Python программ. Кадр бүрт маскнаас гаднах үс, хувцас, гар, арын дэвсгэрийн пикселүүдийг өөрчлөлгүй (кодлохоос өмнө `0` өөрчлөгдсөн пиксел) хэвээр хадгална.

Программыг **Pexels 9365381** ([эх сурвалж](SOURCES.md#1-бодит-туршилтын-видеонууд) · [татах ба бэлтгэх заавар](#42-бодитоор-ажиллуулсан-команд-ба-нэгж-тестүүд), `input.mp4`, 1280×720, 25 fps, 200 кадр — нэг кадрт 5 нүүр) болон NASA Johnson-ий **Expedition 44-45 Crew Introduction** ([эх сурвалж](SOURCES.md#1-бодит-туршилтын-видеонууд) · [татах ба бэлтгэх заавар](#42-бодитоор-ажиллуулсан-команд-ба-нэгж-тестүүд), `data/raw/expedition_44_45.webm`, 1280×720, 29.97 fps, 2,482 кадр) бичлэгүүд дээр шалгасан.

**Гол үр дүн (QA тайлангаар баталгаажсан):**
- **5 нүүр зэрэг бүрхэлт (`Pexels 9365381`):** Нүдээр шалгахад **`200/200`** кадрт таван нүүр (`A–E`) зэрэг бүдгэрсэн; хуучин хувилбарт **`0/200`** байсан.
- **`C` нүүрийн шалгалт:** Автомат шалгалтын цөмийн босгыг (`grad_ratio <= 0.65`) **`195/200`** кадрт давсан; үлдсэн **`5`** кадрт (`#156, #177, #179, #196, #197`) нүд, амны бүдгэрэлтийг тусад нь шалгаж бүгд бүдгэрснийг баталсан.
- **Маскны нарийвчлал:** Нүүрний хүрээний маск `200` кадрын нийлбэрээр (`2,988,009 px`) тэгш өнцөгт маскаас (`4,145,050 px`) **`27.91%` цөөн** пиксел хамарч, үс, гар, хувцас, арын дэвсгэрийг хэвээр хадгалсан (кодлохоос өмнө маскны гаднах өөрчлөлт `0`).
- **NASA Expedition 44-45:** Репод буй бүтэн NASA видео, GIF нь **өмнөх хувилбарын гаралт**; засварын дараа уг бичлэгийн **`12` хяналтын кадрыг** шалгасан.

![Pexels 9365381 (0.00–2.96 с): эх бичлэг ба зассан output_retest.mp4-ийн зэрэгцүүлэлт](results/gifs/face_blur_demo.gif)

*Зураг 1 (GIF). Pexels 9365381 бичлэгийн эхний 75 кадрын (`0.00–2.96 с`) эх дүрс (зүүн) болон зассан `output_retest.mp4` гаралт (баруун): доош харсан, халхлагдсан болон хоёр талын профайл бүх `5/5` нүүрний зөвхөн нүүрний хэсэг бүдгэрч, гар, цамц, үс, арын хана тод хэвээр үлдэнэ.*

![#75 кадр (3.00 с): эх дүрс, зассан кодын --mode rect горим ба нүүрний хүрээний бүдгэрүүлэлт](results/images/comparison.png)

*Зураг 2. Pexels `#75` кадр (`3.00 с`, 5 нүүр) дээр ижил илрүүлэлт болон ижил Gaussian blur цөмтэй үед зассан кодын `--mode rect` горим (дунд, `21,168 px`) нь тэгш өнцөгт булангаар цамц, гар, үс, самбарыг хамт бүдгэрүүлж байхад `--mode contour` горим буюу `output_retest.mp4` (баруун, `15,687 px`) нь зөвхөн нүүрний хүрээг дагаж `5,481 px` (`25.89%`) арын дэвсгэрийг хэвээр хадгална.*

---

## 1. Арга зүй ба загварын тохиргоо

### 1.1 Ашигласан API, сангууд ба загвар

- **Python ба сангуудын шалгасан хувилбар:** `Python 3.14.4`, `mediapipe==1.2.3`, `opencv-contrib-python==4.14.0.94`, `numpy==2.5.5`, `matplotlib==3.11.2`, `pillow==13.0.0`, системийн `ffmpeg` / `ffprobe`.
- **Үндсэн цэг илрүүлэгч (MediaPipe Face Landmarker):** [MediaPipe Face Landmarker Python API](https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker/python) (`mp.tasks.vision.FaceLandmarker`). Видео горимд `RunningMode.VIDEO` ашиглаж, кадр бүрт хатуу өсөх миллисекунд хугацааны тэмдэглэгээ (`ts_ms = max(prev + 1, round(idx * 1000 / fps))`) дамжуулан `detect_for_video` дууддаг.
- **Олон нүүр болон дээд хязгаар:** `FaceLandmarkerOptions` дээр `num_faces=10` тохируулж олон нүүр зэрэг илрүүлэхийг идэвхжүүлсэн. MediaPipe-ийн баримтаар `num_faces` нь `Integer > 0` (анхдагч утга `1`, `num_faces > 1` үед кадр хоорондын цэгийн гөлгөршүүлэлт унтардаг). Бид `num_faces=10, 50, 100` утгууд алдаагүй хүлээн авч буйг шалгасан; бодит дээд тоо нь дотоод илрүүлэлт болон NMS-ээр хязгаарлагддаг.
- **Хосолсон илрүүлэлт, цэгийн тулгалт ба YuNet нөөц хэлбэр (`--detector hybrid`):**
  1. Бүрэн кадр дээр `FaceLandmarker` (`RunningMode.VIDEO`) жижиг/алслагдсан нүүрийг орхих тул *Mastering OpenCV 4 with Python* номын 11-р бүлгийн хоёр шатлалт зарчмаар OpenCV YuNet (`cv2.FaceDetectorYN`, `score_threshold=0.55`) бүрэн кадр дээр ажиллуулж, `2.4×` өргөтгөсөн ROI дээр `FaceLandmarker` (`RunningMode.IMAGE`) дуудна ([faceblur/landmarks.py](faceblur/landmarks.py)).
  2. **Давхар жижиг хайрцаг шүүлт (`_containment_ratio`):** Том нүүрний маск дотор багтсан жижиг давхар илрүүлэлтийг (`containment > 0.70`, `area > 1.8×`) алгасна.
  3. **Байршлын тулгалт (`_contour_covers_yunet_kps`):** `MediaPipe`-ийн буцаасан хүрээг YuNet-ийн хайрцаг (`IoU >= 0.25`) болон 5 гол цэгтэй (`cv2.pointPolygonTest(..., measureDist=True) >= -1.5`) шалгаж, хэрэв хажуу өнцөгт цэг буруу зөрж суусан бол голоод ROI/нөөц маскаар солино.
  4. **Нөөц нүүрний хүрээ (`build_yunet_fallback_detection`, `--yunet-fallback-threshold 0.70`):** Профайл, доош харсан эсвэл захад орсон нүүрэнд YuNet нь 5 цэгийн хамт өндөр итгэлцэлтэй (`>= 0.70`) илэрсэн атлаа `FaceLandmarker` цэг буцаагаагүй тохиолдолд, YuNet-ийн нүд–амны тэнхлэг ба хайрцгаас 24 цэгийн нарийссан зууван дээр 5 гол цэгийн 8 цэгийн хамгаалалтын нэмэлт залган `convexHull` + Sutherland–Hodgman захын зүсэлтээр нүүрний маск (`yunet_fallback`) байгуулна. (Цэвэр MediaPipe горимыг `--detector mediapipe`-аар сонгоно.)
- **Загварын албан ёсны эх сурвалж ба зам:**
  1. `models/face_landmarker.task` (3.6 MB, Apache-2.0) — [Google AI Edge](https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task) ([Model card](https://huggingface.co/litert-community/MediaPipe-FaceLandmarker)).
  2. `models/face_detection_yunet_2023mar.onnx` (227 KB, MIT) — [OpenCV Zoo YuNet](https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx).

### 1.2 Нүүрний гадна хүрээ, маск ба Gaussian blur

1. **Хүрээ холбох дараалал:** `MediaPipe` цэг олдсон үед `FACE_LANDMARKS_FACE_OVAL` (36 цэг: магнай → баруун чамархай/шанаа → эрүү → зүүн шанаа/чамархай → магнай)-ийг нүд, хөмсөг, хамар, уруулын цэгүүдтэй нэгтгэн `cv2.convexHull` + `1.5 px` гадна нөөцөөр битүү хүрээ үүсгэнэ; `FaceLandmarker` унасан профайл/доош харсан нүүрэнд `yunet_fallback` ижил үүргийг гүйцэтгэнэ ([faceblur/landmarks.py](faceblur/landmarks.py)).
2. **Кадрын захын тохируулга:** Sutherland–Hodgman алгоритмаар олон өнцөгтийг `[0, width - 1] × [0, height - 1]` хэмжээст зүсэж тааруулна.
3. **Зөвхөн маск дотор бүдгэрүүлэх ба зөөлрүүлэлт:** Нүүрний ROI муж `[y1:y2, x1:x2]` дээр PyImageSearch-ийн жишээтэй ижил, нүүрний хэмжээнд хувь тэнцүүлсэн сондгой цөмтэй (`k = odd(dim / 1.8)`) `cv2.GaussianBlur` тооцсон. Ирмэгийн зөөлрүүлэлтийг `cv2.distanceTransform`-аар **зөвхөн хоёртын маскны дотор талд** (`feather_frac=0.08`, `2..12 px`) хийж, маскнаас гаднах бүх пикселийг эх кадртай бит бүрээр ижил үлдээсэн ([faceblur/blur.py](faceblur/blur.py)).
4. **Нүүргүй кадр ба зураг авч буй хүн:** Нүүр илрээгүй кадрыг өөрчлөлтгүй шууд дамжуулна; илэрсэн бүх нүүрийг ялгалгүй ижил дарааллаар боловсруулна.

### 1.3 Лавлагаа

- **Тэгш өнцөгт бүдгэрүүлэлтийн суурь:** [PyImageSearch — Blur and anonymize faces with OpenCV and Python](https://www.pyimagesearch.com/2020/04/06/blur-and-anonymize-faces-with-opencv-and-python/) (Adrian Rosebrock, 2020) — `--mode rect` горимоор ижил илрүүлэлт, ижил Gaussian blur цөмтэй харьцуулсан.
- **Онолын баримт:** *Mastering OpenCV 4 with Python* (Chapter 11: "Face Detection, Tracking, and Recognition").
- **Хэлбэрийн жишиг зураг:** Даалгаварт хавсаргасан `face blur.jpg` (олон өнцгөөр харсан нүүрний хүрээ дагаж нүд, хамар, ам сарнисан жишиг). Бүх эх ба лицензийн бүртгэл: [SOURCES.md](SOURCES.md).

---

## 2. Pexels 9365381 туршилт — Өмнөх ба шинэ QA дүн (баталгаажсан)

### 2.1 Ашигласан клип ба видеоны тулгалт

- **Эх клип (репод орохгүй түүхий видео):** `Pexels 9365381` ([эх сурвалж ба лиценз](SOURCES.md#1-бодит-туршилтын-видеонууд) · [татах ба тайрах заавар](#42-бодитоор-ажиллуулсан-команд-ба-нэгж-тестүүд)) бичлэгийн `00:00:02–00:00:10` хэсгээс `input.mp4` (`1280×720`, `25/1 fps`, `200` кадр, `8.000 с`, аудиогүй, H.264) бэлтгэн шалгасан. Кадр бүрт зүүнээс баруун тийш 5 хүн (`A`: зүүн урд доош харсан 3/4, `B`: зүүн арын халхлагдсан 3/4, `C`: дунд зогсоо урд/3/4, `D`: баруун урд 3/4/профайл, `E`: баруун захын профайл) бий.
- **Статистик ба дахин нээгдэх шалгалт:** [pexels_run_stats_baseline.json](results/csv/pexels_run_stats_baseline.json) (суурь) ба [pexels_run_stats_retest.json](results/csv/pexels_run_stats_retest.json) (шинэ). `ffprobe -count_frames` болон `ffmpeg -v error -f null -`-ээр `1280×720`, `25/1 fps`, `200` кадр, `8.000 с`, аудиогүй (`has_audio: false`), `0` код тайлалтын алдаатай баталгаажсан.

### 2.2 Өмнөх (суурь) ба шинэ (зассан) хувилбарын харьцуулалт (`200` кадр)

| Үзүүлэлт | Өмнөх хувилбар (суурь `output.mp4`) | Шинэ хувилбар (`output_retest.mp4`, баталгаажсан) | Тайлбар |
|---|---:|---:|---|
| Нийт илэрсэн нүүр | `359` | **`1,000`** (`yunet_fallback: 713`, `yunet_roi: 287`) | `200 × 5 = 1,000` боломжит тохиолдлын `100%` |
| 5 нүүр зэрэг бүдгэрсэн кадр | `0 / 200` (`1:51, 2:139, 3:10`) | **`200 / 200`** (`{"5": 200}`) | Бүх 200 кадрт 5/5 нүүр тасралтгүй |
| **A** (зүүн урд, доош/профайл) | `3` бүртгэл / **`2 / 200`** бодит бүдгэрэлт (`#10` маск зөрсөн) | **`200 / 200`** | Автомат цөм болон нүдээр `200/200` |
| **B** (зүүн арын, халхлагдсан) | **`0 / 200`** | **`200 / 200`** | Автомат цөм болон нүдээр `200/200` |
| **C** (дунд зогсоо) | **`200 / 200`** | **`200 / 200`** | Автомат цөмийн босгыг `195/200` кадрт давсан; үлдсэн 5 кадрт (`#156, #177, #179, #196, #197`) нүд (`0.132..0.192`), амны (`0.122..0.413`) бүдгэрэлтийг тусад нь шалгасан |
| **D** (баруун урд, тонгойсон/3/4) | **`145 / 200`** (`55` кадр алга) | **`200 / 200`** | 4.52–5.84 с зэрэг тасралт бүрэн арилсан |
| **E** (баруун зах, профайл) | `11` бүртгэл / **`0 / 200`** цөм (хацар руу зөрсөн) | **`200 / 200`** | Автомат цөм болон нүдээр `200/200` |
| Маскны гаднах пиксел (кодлохын өмнө) | `0` | **`0`** (`200/200` кадрт) | `outside_mask_verified: true` |
| Нүд/хөмсөг/хамар/ам маскнаас гарах | `0` | **`0`** | `outside_feature_hits`: бүгд `0` |
| Боловсруулах хурд | `23.98 с` (`8.34 fps`) | `28.47 с` (`7.03 fps`) | `--verify-outside-mask`-тай |

- **Тэгш өнцөгт (`--mode rect`) vs нүүрний хүрээ (`--mode contour`) харьцуулалт:** Зассан кодоор `#75` кадр (`3.00 с`) дээр `--mode rect` нь `21,168 px`, харин `--mode contour` нь `15,687 px` маск ашиглан **`5,481 px` (`25.89%`)** дэвсгэрийг хөндөлгүй үлдээсэн ([comparison.png](results/images/comparison.png)). Бүтэн `200` кадр дээр `total_rect_pixels = 4,145,050 px`, `total_mask_pixels = 2,988,009 px` буюу нийт **`1,157,041 px` (`27.91%`)** гаднах пиксел хадгалагдсан.
- **Нүдээр бүтэн `200` кадр шалгасан QA баталгаажилт:** `#75` кадр, өмнө унадаг/зөрдөг байсан `#10 (A)`, `#16, #109, #138, #188 (E)`, `#125 (D)` кадрууд болон 5 хүний `0..199` бүх кадрыг шалгахад нүүр тод үлдсэн, маск өөр газар зөрсөн эсвэл түр тасарсан кадр **`0 / 200`** байв.

---

## 3. NASA Expedition 44-45 шалгалт — Өмнөх бүтэн гаралт ба засварын дараах 12 хяналтын кадр

### 3.1 Засварын дараа 12 хяналтын кадрыг шалгасан дүн

Засварын дараа NASA `Expedition 44-45` бичлэгийг ([эх сурвалж ба лиценз](SOURCES.md#1-бодит-туршилтын-видеонууд) · [татах заавар](#42-бодитоор-ажиллуулсан-команд-ба-нэгж-тестүүд), `data/raw/expedition_44_45.webm`) `#0..#2160` кадр хүртэл дарааллаар уншиж, өмнө зөв гарч байсан болон хүнд нөхцөлтэй **12 хяналтын кадрыг** (`#120, #270, #395, #435, #480, #665, #1020, #1140, #1500, #1830, #1950, #2160`) дахин шалгасан:

- **Өмнө ажиллаж байсан гол кадрууд хадгалагдаж сайжирсан:** `#270` (`n=1, mediapipe_video` — AR шилний дотор илэрч байсан давхар жижиг нүдний хайрцаг `_containment_ratio` шүүлтээр арилсан), `#480` (`n=2, mediapipe_video`), `#1500` (`n=3, mediapipe_video`), `#1950` (`n=6, yunet_roi × 6`), `#2160` (`n=4, yunet_roi × 3 + yunet_fallback × 1`), `#1830` (`n=1, yunet_roi`).
- **Сөрөг болон хүнд нөхцөлийн кадрууд:** Нүүргүй гарын удирдлагын `#1020` кадрт `n=0` (хуурамч илрүүлэлт гарахгүй); харанхуй симулятор/профайлын өмнө нь алдагддаг байсан `#120` (`n=4`), `#395` (`n=1, yunet_fallback`), `#435` (`n=1, yunet_fallback`), `#665` (`n=2, yunet_fallback`), `#1140` (`n=3, yunet_fallback`) кадрууд нэмж илэрсэн.
- **Бүх 12 хяналтын кадрт:** маскны гаднах өөрчлөгдсөн пиксел `out_chg = 0`, гол шинж маскнаас гарах `feat_out = 0`.

### 3.2 Одоо байгаа бүтэн NASA видео ба зураг/GIF (өмнөх хувилбарын гаралт)

> [!NOTE]
> Дорх бүтэн NASA видео, GIF болон аудитын файлууд нь **өмнөх (YuNet fallback болон давхар хайрцаг шүүлт нэмэхээс өмнөх) хувилбарын гаралт** болно:
> - Бүтэн боловсруулсан MP4 (`2,482` кадр, `3,259` нүүр): [expedition_44_45_blurred.mp4](results/videos/expedition_44_45_blurred.mp4)
> - ОУСС-ийн `63.5–69.5 с` урьдчилсан GIF: [expedition_face_blur_preview.gif](results/gifs/expedition_face_blur_preview.gif)
> - Өмнөх харьцуулсан зургууд ба аудитын CSV/JSON: [hero_comparison.png](results/images/hero_comparison.png), [comparison_frame_270.png](results/images/comparison_frame_270.png), [comparison_frame_480.png](results/images/comparison_frame_480.png), [comparison_frame_1500.png](results/images/comparison_frame_1500.png), [comparison_frame_1950.png](results/images/comparison_frame_1950.png), [expedition_44_45_audit.csv](results/csv/expedition_44_45_audit.csv), [run_stats.json](results/csv/run_stats.json), [audit_summary.json](results/csv/audit_summary.json)

![Өмнөх хувилбарын NASA гаралт: 63.5–69.5 секундын preview GIF](results/gifs/expedition_face_blur_preview.gif)

| Үзүүлэлт (өмнөх NASA бүтэн ажиллалт) | Эх (`data/raw/expedition_44_45.webm`) | Гаралт (`results/videos/expedition_44_45_blurred.mp4`) |
|---|---|---|
| Кодек / Хэмжээ | VP8, `1280 × 720` | H.264 (`yuv420p`), `1280 × 720` |
| Уншсан кадр / FPS | `2,482` / `29.97003` (`30000/1001`) | `2,482` / `29.97003` (`30000/1001`) |
| Хугацаа / Аудио | `82.828 с` / Vorbis аудиотой | `82.816 с` / `has_audio: false` |
| Илэрсэн нийт нүүр | — | `3,259` (1,746 кадрт; 736 нүүргүй кадр хэвээр; маскны гаднах өөрчлөлт `0`) |

---

## 4. Ажиллуулах заавар, нэгж тест ба файлууд

- **Шалгасан орчин:** Linux (`Ubuntu`, `Python 3.14.4`). Windows дээр `ffmpeg` суугаагүй бол `--writer opencv` автоматаар ашиглагдана.

### 4.1 Орчин ба загвар бэлдэх

**Linux (bash):**
```bash
sudo apt install ffmpeg   # H.264 MP4 гаралт болон GIF-д шаардлагатай
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python scripts/download_models.py
```

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python scripts\download_models.py
```

### 4.2 Бодитоор ажиллуулсан команд ба нэгж тестүүд

```bash
# 1. Нэгж тестүүд (6/6 OK — захын зүсэлт, тэг нүүр, давхцал, YuNet fallback, хазгай хүрээ шүүлт, CLI алдаанууд)
python -m unittest discover -s tests -v

# 2. Pexels 9365381 клипийн эхний 8 сек (200 кадр) бэлдэж боловсруулах жишээ
curl -fL --retry 2 "https://www.pexels.com/download/video/9365381/" -o data/raw/pexels_9365381.mp4
ffmpeg -ss 00:00:02 -i data/raw/pexels_9365381.mp4 -t 8 \
  -map 0:v:0 -vf "scale='min(1280,iw)':-2" \
  -c:v libx264 -crf 18 -pix_fmt yuv420p -an data/raw/pexels_input.mp4

python blur_faces.py \
  --input data/raw/pexels_input.mp4 \
  --output results/videos/pexels_contour.mp4 \
  --verify-outside-mask \
  --save-stats results/csv/pexels_run_stats.json

# --mode rect харьцуулалтын суурь гаргах
python blur_faces.py --input data/raw/pexels_input.mp4 --output results/videos/pexels_rect.mp4 --mode rect

# 3. NASA Expedition 44-45 бичлэг татаж боловсруулах жишээ
mkdir -p data/raw
curl -L -A "TDBAssignment6/1.0" \
  "https://upload.wikimedia.org/wikipedia/commons/b/b3/Expedition_44-45_Crew_Introduction.webm" \
  -o data/raw/expedition_44_45.webm
python blur_faces.py \
  --input data/raw/expedition_44_45.webm \
  --output results/videos/expedition_44_45_blurred.mp4 \
  --verify-outside-mask \
  --save-stats results/csv/run_stats.json

# 4. Буруу оролтын алдаа шалгах жишээ (exit=1)
python blur_faces.py --input data/raw/does_not_exist.webm --output results/videos/err.mp4
```

### 4.3 Гол файлууд

| Зам | Тайлбар |
|---|---|
| [blur_faces.py](blur_faces.py) | Командын мөрийн үндсэн программ (`--input`, `--output`, `--mode`, `--detector`, `--yunet-fallback-threshold`, `--verify-outside-mask`) |
| [faceblur/landmarks.py](faceblur/landmarks.py) | MediaPipe `FaceLandmarker`, YuNet ROI, `_contour_covers_yunet_kps`, `_containment_ratio`, `build_yunet_fallback_detection`, Sutherland–Hodgman захын зүсэлт |
| [faceblur/blur.py](faceblur/blur.py) | Нүүрний хэмжээнд тохирсон Gaussian blur, дотор талын зөөлрүүлэлт, 478/5 цэгийн дотор багталт ба гаднах пиксел шалгалт |
| [faceblur/videoio.py](faceblur/videoio.py) | Оролт/загвар/гаралтын замын хамгаалалт, `ffprobe` тулгалт, FFmpeg/OpenCV бичигч |
| [scripts/download_models.py](scripts/download_models.py) | Албан ёсны `face_landmarker.task` ба `face_detection_yunet_2023mar.onnx` татаж SHA-256 шалгах скрипт |
| [scripts/make_comparisons.py](scripts/make_comparisons.py) | Өмнөх NASA харьцуулсан зураг, GIF, аудитын CSV үүсгэгч |
| [scripts/inspect_timeline.py](scripts/inspect_timeline.py) | Гаралтын видеог дахин нээж FPS/кадрын тоо ба тэг/олон нүүртэй мужийг шалгах скрипт |
| [tests/test_face_blur.py](tests/test_face_blur.py) | 6 нэгж тест (`6/6 OK`) |
| [results/images/comparison.png](results/images/comparison.png) · [results/gifs/face_blur_demo.gif](results/gifs/face_blur_demo.gif) | Pexels `#75` харьцуулсан зураг ба `0.00–2.96 с` GIF (`output_retest.mp4`-оос) |
| [results/csv/pexels_run_stats_baseline.json](results/csv/pexels_run_stats_baseline.json) · [results/csv/pexels_run_stats_retest.json](results/csv/pexels_run_stats_retest.json) | Pexels `200` кадрын суурь болон шинэ хэмжилтийн статистик |
| [requirements.txt](requirements.txt) · [SOURCES.md](SOURCES.md) | Сангуудын хувилбар ба эх сурвалж, лицензийн бүртгэл |
