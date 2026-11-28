# Эх сурвалж ба лиценз (SOURCES)

Энэ файлд ашигласан видео, урьдчилан сургасан загвар, Python сангууд болон онолын лавлагаа материалын албан ёсны холбоос, зохиогч, лицензийг бүртгэв.

## 1. Бодит туршилтын видеонууд

| Нэр | Албан ёсны эх | Зохиогч / Огноо | Лиценз | Хэмжээ ба үргэлжлэх хугацаа | Ашигласан завсар |
|---|---|---|---|---|---|
| `Pexels 9365381` (`input.mp4`, олон нүүртэй хяналтын клип) | [Pexels 9365381: People Discussing During a Meeting](https://www.pexels.com/video/people-discussing-during-a-meeting-9365381/) ([шууд татах](https://www.pexels.com/download/video/9365381/)) | Mikhail Nilov | [Pexels License](https://www.pexels.com/license/) (үнэгүй ашиглах боломжтой, attribution заавал биш; эх сурвалжийг тэмдэглэв) | Эх файл: 1280×720, 25 fps, 542 кадр, 21.68 с, 3,496,645 байт, SHA-256 `c13d8c3a6ac19df6dcc4d04f12d1e5fbfcc63ab0c7b45bd23078a961cb3ae525`<br>Тайрсан `input.mp4`: 1280×720, 25 fps, 200 кадр, 8.000 с, 1,818,635 байт, SHA-256 `6d38340d102d0d084a13231ca6892dc09176ac5d7fea5ccbcfd2a93941a11aeb` | `00:00:02–00:00:10` (8.000 с, 200 кадр) |
| `data/raw/expedition_44_45.webm` | [Wikimedia Commons: Expedition 44-45 Crew Introduction](https://commons.wikimedia.org/wiki/File:Expedition_44-45_Crew_Introduction.webm) ([шууд татах](https://upload.wikimedia.org/wikipedia/commons/b/b3/Expedition_44-45_Crew_Introduction.webm)) | NASA Johnson (`@ReelNASA`), 2015-03-18 | **Public domain** (`PD NASA`, `Copyrighted: False`) | 1280×720, 29.97 fps (`30000/1001`), 2,482 кадр, 82.828 сек, 26,646,540 байт, SHA-256 `ea2a545ecba2123e1ae79036307793cccad4b7638f5fd25e44489af477a08598` | Бүтэн клип (`00:00.0–01:22.8`, өмнөх бүтэн гаралт) болон засварын дараах `#120–#2160` хяналтын 12 кадр |
| `Pexels 8421355` (`results/local_only/card_input.mp4`, хөдөлж буй төлбөрийн карт) | [Pexels 8421355: Paying with a Credit Card at a Grocery Store Checkout](https://www.pexels.com/video/paying-with-a-creditcard-8421355/) ([шууд татах](https://www.pexels.com/download/video/8421355/)) | Pexels бүтээгч | [Pexels License](https://www.pexels.com/license/) (үнэгүй ашиглах боломжтой) | Эх файл: 3840×2160, 25 fps, 203 кадр, 8.12 с, 23,407,966 байт, SHA-256 `8b90a173c4193b2a197f37558ddeb0ccdd8580cd4a7fb0e2041f44198faad7d5`<br>Тайрсан `card_input.mp4`: 1280×720, 25 fps, 173 кадр, 6.92 с, 1,579,322 байт, SHA-256 `a16d7eac5557c47b8c1cc6bef72916e6f82b831fa47a135db26fbf901f46b9e9` | `00:01.20–00:08.12` (6.92 с, 173 кадр) |
| `Pexels 6062485` (`results/local_only/board_input.mp4`, самбар дээрх бичиг) | [Pexels 6062485: People Writing on a Whiteboard](https://www.pexels.com/video/people-writing-on-a-whiteboard-6062485/) ([шууд татах](https://www.pexels.com/download/video/6062485/)) | Pexels бүтээгч | [Pexels License](https://www.pexels.com/license/) (үнэгүй ашиглах боломжтой) | Эх файл: 3840×2160, 25 fps, 348 кадр, 13.92 с, 24,554,903 байт, SHA-256 `0d6cfe469834df86261e57d494b07ed22427bf16245fb80148e70c8903465181`<br>Тайрсан `board_input.mp4`: 1280×720, 25 fps, 150 кадр, 6.00 с, 1,573,268 байт, SHA-256 `7005319caff48ecdf995d78402c7499cd95e8c397afc488d498a47f65e428d9a` | `00:06.16–00:12.16` (6.00 с, 150 кадр) |

Тэмдэглэл: Түүхий болон локалд тайрсан эх видео файлууд (`data/raw/`, `results/local_only/`) нь `.gitignore`-оор Git-ээс хасагдсан. Дээрх албан ёсны холбоосоор татаж авч дахин боловсруулж болно.

## 2. Загварын файлууд ба албан ёсны эх сурвалж

| Загвар | Зам (репо дотор) | Албан ёсны эх сурвалж | Лиценз | Хэмжээ ба SHA-256 |
|---|---|---|---|---|
| MediaPipe Face Landmarker (`float16`) | `models/face_landmarker.task` | [Google AI Edge MediaPipe Face Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker/python) · [Татах холбоос](https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task) · [Model card](https://huggingface.co/litert-community/MediaPipe-FaceLandmarker) | Apache-2.0 | 3,758,596 байт, `64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff` |
| OpenCV Zoo YuNet (`2023mar`) | `models/face_detection_yunet_2023mar.onnx` | [OpenCV Zoo YuNet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) · [Татах холбоос](https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx) | MIT | 232,589 байт, `8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4` |

## 3. Ашигласан Python сан ба системийн хэрэгсэл

| Сан / Хэрэгсэл | Шалгасан хувилбар | Лиценз | Зориулалт |
|---|---|---|---|
| Python | 3.14.4 | PSF | Ажиллах орчин |
| `mediapipe` | 1.2.3 | Apache-2.0 | `FaceLandmarker` (`RunningMode.VIDEO` / `IMAGE`), 478 нүүрний цэг, `FACE_LANDMARKS_FACE_OVAL` |
| `opencv-contrib-python` | 4.14.0.94 | Apache-2.0 | Видео унших/бичих, `cv2.FaceDetectorYN`, `cv2.convexHull`, `cv2.fillPoly`, `cv2.GaussianBlur`, `cv2.distanceTransform` |
| `numpy` | 2.5.5 | BSD-3-Clause | Маск, координат, пиксел шалгалт |
| `matplotlib` / `pillow` | 3.11.2 / 13.0.0 | PSF / HPND | Харьцуулсан зураг, GIF үүсгэх |
| `ffmpeg` / `ffprobe` | систем | LGPL/GPL | H.264 MP4 гаралт, GIF үүсгэх, урсгалын метадата шалгах |

## 4. Онол, харьцуулалтын лавлагаа

- **PyImageSearch (харьцуулалтын тэгш өнцөгт суурь):** Adrian Rosebrock, *Blur and anonymize faces with OpenCV and Python*, 2020-04-06 — <https://www.pyimagesearch.com/2020/04/06/blur-and-anonymize-faces-with-opencv-and-python/>
- **MediaPipe Face Landmarker Python баримт бичиг:** Google AI Edge — <https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker/python>
- **Mastering OpenCV 4 with Python (Chapter 11):** Alberto Fernández Villán, *Face Detection, Tracking, and Recognition*, Packt Publishing — <https://github.com/PacktPublishing/Mastering-OpenCV-4-with-Python/tree/master/Chapter11/01-chapter-content>
- **Хэлбэрийн лавлагаа зураг:** Даалгаварт хавсаргасан `face blur.jpg` (олон өнцгийн нүүрний гадна хүрээний бүдгэрүүлэлтийн жишиг).
