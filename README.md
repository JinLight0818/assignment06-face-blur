# Нүүрний цэгүүдийг илрүүлж, бичлэгийн нүүрийг хүрээгээр нь бүдгэрүүлэх

Python программ бичлэгт илэрсэн нүүр бүрийг магнай, шанаа, эрүүний хүрээгээр нь бүдгэрүүлнэ. Таван нүүртэй Pexels туршилтын **200/200 кадрт** тавуулаа бүдгэрсэн. Өмнөх хувилбарт нэг ч кадрт таван нүүр зэрэг бүдгэрээгүй.

![Pexels туршилтын эх бичлэг ба бүдгэрүүлсэн гаралт](results/gifs/face_blur_demo.gif)

*Зураг 1. Бэлтгэсэн бичлэгийн 0.00–2.96 с. Зүүн талд эх дүрс, баруун талд нүүрний хүрээгээр бүдгэрүүлсэн гаралт.*

![75-р кадрын эх дүрс, тэгш өнцөгт болон нүүрний хүрээний бүдгэрүүлэлт](results/images/comparison.png)

*Зураг 2. 75 дугаартай кадр (3.00 с). Зүүн талд эх дүрс, дунд нь тэгш өнцөгт маск, баруун талд нүүрний хүрээ дагасан маск. Дунд дүрсэнд үс, цамцны хэсэг мөн бүдгэрчээ.*

[Туршилтын дүн](#21-ашигласан-клип-ба-видеоны-тулгалт) · [Ажиллуулах заавар](#42-бодитоор-ажиллуулсан-команд-ба-нэгж-тестүүд) · [Эх сурвалж](SOURCES.md)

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

- **Маскны хамарсан талбай:** Ижил илрүүлэлт, ижил Gaussian цөмөөр `#75` кадрыг (3.00 с) боловсруулахад тэгш өнцөгт маск `21,168 px`, нүүрний хүрээ дагасан маск `15,687 px` хамарсан. Талбайн зөрүү нь `5,481 px` (`25.89%`). Бүх 200 кадрын нийлбэрээр нүүрний хүрээ дагасан маск `2,988,009 px` хамарсан нь тэгш өнцөгт маскны `4,145,050 px`-ээс `1,157,041 px` буюу **27.91% цөөн**. [Кадрын харьцуулалт](results/images/comparison.png).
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
| Илэрсэн нийт нүүр | — | `3,259` (1,746 кадрт; нүүр илрээгүй 736 кадрыг хэвээр дамжуулсан; маскны гаднах өөрчлөлт `0`) |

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

Доорх командыг репогийн үндсэн хавтсаас ажиллуул. Татсан бичлэг `data/raw/` дотор, шинэ видео ба статистик `results/local_only/` дотор хадгалагдана.

```bash
# 1. Нэгж тестүүд (9/9 OK — захын зүсэлт, тэг нүүр, давхцал, YuNet fallback, хазгай хүрээ шүүлт, вебкамер ба бодит цагийн pacing, бүсийн дагалт)
python -m unittest discover -s tests -v

# 2. Pexels 9365381 бичлэгийн 2–10 с хэсгийг бэлтгэж боловсруулах жишээ
mkdir -p data/raw results/local_only
curl -fL --retry 2 "https://www.pexels.com/download/video/9365381/" -o data/raw/pexels_9365381.mp4
ffmpeg -ss 00:00:02 -i data/raw/pexels_9365381.mp4 -t 8 \
  -map 0:v:0 -vf "scale='min(1280,iw)':-2" \
  -c:v libx264 -crf 18 -pix_fmt yuv420p -an data/raw/pexels_input.mp4

python blur_faces.py \
  --input data/raw/pexels_input.mp4 \
  --output results/local_only/pexels_contour.mp4 \
  --verify-outside-mask \
  --save-stats results/local_only/pexels_run_stats.json

# --mode rect харьцуулалтын суурь гаргах
python blur_faces.py --input data/raw/pexels_input.mp4 --output results/local_only/pexels_rect.mp4 --mode rect

# 3. NASA Expedition 44-45 бичлэг татаж боловсруулах жишээ
curl -L -A "TDBAssignment6/1.0" \
  "https://upload.wikimedia.org/wikipedia/commons/b/b3/Expedition_44-45_Crew_Introduction.webm" \
  -o data/raw/expedition_44_45.webm
python blur_faces.py \
  --input data/raw/expedition_44_45.webm \
  --output results/local_only/expedition_44_45_blurred.mp4 \
  --verify-outside-mask \
  --save-stats results/local_only/expedition_44_45_run_stats.json

# 4. Буруу оролтын алдаа шалгах жишээ (exit=1)
python blur_faces.py --input data/raw/does_not_exist.webm --output results/local_only/err.mp4

# 5. Вебкамераар шууд нүүр бүдгэрүүлэх (q эсвэл Esc дарж зогсооно; гаралт results/local_only/ руу бичигдэнэ)
.venv/bin/python live_blur.py \
  --camera 0 \
  --output results/local_only/my_face_live.mp4 \
  --verify-outside-mask \
  --save-stats results/local_only/my_face_live_stats.json
```

### 4.3 Гол файлууд

| Зам | Тайлбар |
|---|---|
| [blur_faces.py](blur_faces.py) | Видео файлын нүүр бүдгэрүүлэх CLI (`--input`, `--output`, `--mode`, `--detector`, `--yunet-fallback-threshold`, `--verify-outside-mask`) |
| [live_blur.py](live_blur.py) | Вебкамераас шууд нүүр бүдгэрүүлэх CLI (`--camera`, `--output`, `--mirror`, бодит цагийн хугацааны тэмдэглэгээтэй бичилт, `q`-ээр хаах) |
| [blur_regions.py](blur_regions.py) | Нүүрнээс өөр дурын 4 булан бүхий бүсийг дагаж бүдгэрүүлэх CLI (`--quad`, `--quad-at`, `--verify-outside-mask`) |
| [faceblur/landmarks.py](faceblur/landmarks.py) | MediaPipe `FaceLandmarker`, YuNet ROI, `_contour_covers_yunet_kps`, `_containment_ratio`, `build_yunet_fallback_detection`, Sutherland–Hodgman захын зүсэлт |
| [faceblur/region_tracker.py](faceblur/region_tracker.py) | SIFT RANSAC + forward-backward LK урсгал, NCC халхлалт/гаралт шалгалт, 4 булангийн гараар сонгогч |
| [faceblur/blur.py](faceblur/blur.py) | Нүүр/бүсийн хэмжээнд тохирсон Gaussian blur, дотор талын зөөлрүүлэлт, 478/5 цэгийн дотор багталт ба гаднах пиксел шалгалт |
| [faceblur/videoio.py](faceblur/videoio.py) | Оролт/загвар/гаралтын замын хамгаалалт, `ffprobe` тулгалт, FFmpeg/OpenCV бичигч |
| [scripts/download_models.py](scripts/download_models.py) | Албан ёсны `face_landmarker.task` ба `face_detection_yunet_2023mar.onnx` татаж SHA-256 шалгах скрипт |
| [scripts/make_comparisons.py](scripts/make_comparisons.py) | Өмнөх NASA харьцуулсан зураг, GIF, аудитын CSV үүсгэгч |
| [scripts/inspect_timeline.py](scripts/inspect_timeline.py) | Гаралтын видеог дахин нээж FPS/кадрын тоо ба тэг/олон нүүртэй мужийг шалгах скрипт |
| [tests/test_face_blur.py](tests/test_face_blur.py) | 9 нэгж тест (`9/9 OK` — вебкамер/бодит цагийн pacing, алдааны хамгаалалт ба хавтгай бүс дагах тест орсон) |
| [results/images/comparison.png](results/images/comparison.png) · [results/gifs/face_blur_demo.gif](results/gifs/face_blur_demo.gif) | Pexels `#75` харьцуулсан зураг ба `0.00–2.96 с` GIF (`output_retest.mp4`-оос) |
| [results/gifs/webcam_face_blur_evidence.gif](results/gifs/webcam_face_blur_evidence.gif) | Миний вебкамерын бичлэгийн `#153–#199` хэсгийн GIF (`47` кадр, `3.41 с`, `480×360`) |
| [results/images/card_comparison.png](results/images/card_comparison.png) · [results/gifs/card_blur_demo.gif](results/gifs/card_blur_demo.gif) | Төлбөрийн карт (`#156`) харьцуулсан зураг ба `3.80–6.88 с` GIF |
| [results/images/board_comparison.png](results/images/board_comparison.png) · [results/gifs/board_blur_demo.gif](results/gifs/board_blur_demo.gif) | Самбарын бичиг (`#67`) харьцуулсан зураг ба `2.00–5.96 с` GIF |
| [results/csv/pexels_run_stats_baseline.json](results/csv/pexels_run_stats_baseline.json) · [results/csv/pexels_run_stats_retest.json](results/csv/pexels_run_stats_retest.json) | Pexels `200` кадрын суурь болон шинэ хэмжилтийн статистик |
| [results/csv/card_run_stats.json](results/csv/card_run_stats.json) · [results/csv/board_run_stats.json](results/csv/board_run_stats.json) | Карт болон самбарын статистик (`card_track.csv`, `board_track.csv` хамт) |
| [requirements.txt](requirements.txt) · [SOURCES.md](SOURCES.md) | Сангуудын хувилбар ба эх сурвалж, лицензийн бүртгэл |

---

## 5. Вебкамераар шууд бүдгэрүүлсэн туршилт

Вебкамерын [live_blur.py](live_blur.py) горимыг би өөрийн бодит вебкамер дээр ажиллуулж, толгойгоо тонгойлгох, хоёр тийш эргүүлэх, халхлах үед нүүрний хүрээний бүдгэрүүлэлт хэрхэн дагаж байгааг шалгасан (`q` дарж бичлэгийг зогсооно, MP4 файл `results/local_only/` дотор хадгалагдана; `--mirror` өгвөл цонх ба гаралтын бичлэг толин чиглэлээр гарна). Камер нээгдэхгүй, загвар дутуу эсвэл гаралтын файл давхар байвал (`--overwrite`-гүй үед) алдаа хэвлээд зогсоно.

![Толгойгоо тонгойлгож, хажуу тийш эргүүлэхэд бүдгэрүүлсэн хэсэг нүүрийг дагаж байгаа нь](results/gifs/webcam_face_blur_evidence.gif)

*Зураг 3. Миний бодит вебкамерын боловсруулсан бичлэгийн `#153–#199` кадраас гаргасан хэсэг (`47` кадр, `3.41 с`, `480×360`): толгойгоо тонгойлгож, хажуу тийш эргүүлэхэд бүдгэрүүлсэн хэсэг нүүрийг дагаж байна.*

Бүтэн вебкамерын туршилтын хязгаарлалт: өмнөх QA шалгалтаар миний нүүр харагдсан `195` кадраас `25`-д нь хурдан эргэлт, хэсэгчилсэн халхлалт, кадрын зах эсвэл огцом өнцгийн үед нүүр тод үлдсэн тул дээрх GIF нь тасралтгүй дагасан хэсгийг харуулна. Анхны бичлэг эхний 5 warmup кадраар (`8.91 fps`) давтамж түгжигдэж удааширч байсан алдааг [live_blur.py](live_blur.py)-д бодит хугацааны pacing-ээр засварлан нэгж тестээр (`test_live_blur_timestamp_pacing_matches_real_duration`) баталгаажуулав; харин бодит вебкамер дээр энэ шинэчилсэн бичилтийг дахин бичиж туршаагүй.

---

## 6. Нүүрнээс өөр хэрэглээ (карт болон самбарын бичиг)

[blur_regions.py](blur_regions.py) болон [PlanarRegionTracker](faceblur/region_tracker.py) нь эхний кадрт заасан дурын 4 булан бүхий бүсийг SIFT RANSAC + forward–backward Lucas–Kanade-аар дагаж, бүс халхлагдсан эсвэл кадраас гарсан үед маскыг унтраан хоосон дэвсгэрийг хөндөлгүй үлдээдэг.

### 6.1 Хөдөлж буй төлбөрийн карт (`Pexels 8421355`, `00:01.20–00:08.12`, `6.92 с`)

![Хөдөлж буй карт: халхлалт ба гараар дахин сонгосны дараах бүдгэрүүлэлт](results/gifs/card_blur_demo.gif)

Гар картыг бүтэн халхалсан `#30–#134` (`105` кадр) хэсэгт маск унтарч, карт буцаж ил гарсан `#135` (`5.40 с`) кадр дээр дөрвөн буланг **нэг удаа гараар дахин сонгосны** (`--quad-at`, `manual_reanchor`) дараа эргэлтийг төгсгөл хүртэл алдаагүй дагуулав. Автомат шалгалтаар бүх `173` кадрын (`1280×720`, `25 fps`) ил харагдсан `68` кадрт бүдгэрч (`reselect_events: [135]`, `#135`-аас хойш `NCC = 0.963..0.998`, `max_outside_pixels_changed = 0`), сонгосон `8` кадрыг (`#0, #16, #29, #75, #130, #135, #156, #172`) нүдээр тулгаж шалгасан — [card_blur_demo.mp4](results/videos/card_blur_demo.mp4) · [Харьцуулсан PNG (#156)](results/images/card_comparison.png) · [card_run_stats.json](results/csv/card_run_stats.json) · [card_track.csv](results/csv/card_track.csv) · [эх сурвалж](SOURCES.md#1-бодит-туршилтын-видеонууд).

### 6.2 Самбар дээрх бичиг (`Pexels 6062485`, `00:06.16–00:12.16`, `6.00 с`)

![Самбар дээрх бичиг: кадраас гартал тасралтгүй дагасан бүдгэрүүлэлт](results/gifs/board_blur_demo.gif)

Анхны кадрт `"BACKLOG"` бичгийн дөрвөн буланг сонгосны дараа самбар 3D эргэж зүүн ирмэгээр кадраас гартал (`#0–#130`, `131` кадр) **дахин сонголтгүй** (`reselect_events: []`, `visible NCC = 0.617..1.000`) тасралтгүй дагаж, самбар гарсан `#131–#149` (`19` кадр)-т маск унтарсан. Автомат шалгалтаар бүх `150` кадрт (`1280×720`, `25 fps`) `max_outside_pixels_changed = 0`, сонгосон `8` кадрыг (`#0, #27, #54, #67, #94, #121, #130, #145`) нүдээр шалгасан — [board_blur_demo.mp4](results/videos/board_blur_demo.mp4) · [Харьцуулсан PNG (#67)](results/images/board_comparison.png) · [board_run_stats.json](results/csv/board_run_stats.json) · [board_track.csv](results/csv/board_track.csv) · [эх сурвалж](SOURCES.md#1-бодит-туршилтын-видеонууд).
