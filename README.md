# 3D_graphics: 떼껄룩 3D 옷 통합본

김은기의 3d-pipeline을 본체로 하고, 이전 팀원의 t-man-fit에서 NeDO로 주름을 더하는 부분을 가져왔다.

| 하는 일 | 폴더 |
|---|---|
| 바지, 니트, 맨투맨 만들기 | `pants_pipeline.py`, `top_pipeline.py` |
| 민소매 원피스 만들기 | `comfort/dress.py`, 치수는 `comfort/dresses.json` |
| 저장할 때 NeDO로 주름 더하기 (GPU 필요) | `wrinkle/` |
| 압력, 사이즈 추천 | `comfort/` |
| 실시간 움직임, 화면 | `engine/`, `webcam_tryon.html` |
| 몸 | `bodies/`, 체형 10종은 `bodies/types/` |

상의(반팔, 민소매, 셔츠, 앞을 연 재킷), 바지(반바지), 치마, 민소매 원피스를 만든다. 모자, 가는 어깨끈, 어깨 트임, 소매 있는 원피스, 패딩은 아직 만들 수 없다.

아래는 본체를 쓰는 방법이다.

## 상품 사진 → 실측 3D 옷

쇼핑몰 상품 사진과 치수표를 넣으면 실측 cm를 지키는 3D 상의(니트·맨투맨)와 바지(GLB)를 만들어 저장한다.
데모와 서비스는 저장된 3D를 요청이 있을 때 꺼내 쓴다. GPU는 필요 없다.

```
products/<상품>/  →  전처리  →  3D 생성  →  검사  →  store/ (버전 저장)  ⇢  get / demo (요청할 때)
```

## 시작하기

Python 3.10 이상.

```
pip install -r requirements.txt
python pipeline.py sync
python pipeline.py status
```

## 쇼핑몰 데모 켜기

```
python pipeline.py demo          # 공개된 상품을 out/ 으로 꺼냄
python studio.py 8010            # http://localhost:8010/shop.html
```

쇼핑몰 선택 → 3D 쇼핑 시작 → 아바타로 보기 / 내 몸에 입히기. 핏 색(빨강 꽉 낌, 초록 잘 맞음, 파랑 여유), 수선 길이, 수선 후 보기, 원단 확대, 지연 측정 평균표가 있다.
`상품 등록` 화면에서 사진과 치수표를 넣으면 같은 파이프라인이 단계별로 돈다.

상품 사진은 브랜드 저작물이라 레포에 없다. `products/`, `under/`(상의에 받쳐 입히는 바지)에 `front.png`를 따로 받아 넣어야 상의를 새로 만들 수 있다.

## 한 벌에 걸리는 시간 재기

```
python bench.py --products <상품 폴더들이 있는 폴더> --repeat 3      # 결과 표: bench_result.md
```

## 상품 넣기

`products/` 아래에 상품마다 폴더를 하나 만든다. 폴더 이름이 상품 ID다.

| 파일 | 내용 |
|---|---|
| `front.jpg`, `back.jpg` | 옷만 펼쳐 놓은 사진. 앞뒤가 한 장에 붙어 있으면 그 한 장만 넣는다. 뒷면이 없으면 앞면을 쓴다. |
| `size.txt` | 쇼핑몰 치수표를 그대로 붙여넣는다. 탭, 쉼표, `\|` 구분과 가로·세로 방향을 모두 읽는다. |
| `fabric.png` | 원단 확대 사진(상의, 선택). 결을 3D 표면에 반영한다. |
| `product.json` | `{"name": "와이드 데님", "gender": "f", "material": "면 100%"}` |

`gender`는 `f`, `m`, `fm`(공용), `k`(아동). `max_stretch_pct`, `note`, `fabric`(denim/cotton/poly), `waist_banding`(허리 고무줄: 전체/일부/없음)은 선택이다. `전체`이면 허리를 몸에 맞춰 늘려 만들고, `일부`는 아직 고무줄 없이 만든다.
허리·엉덩이·총장 실측은 반드시 있어야 한다. 밑위·허벅지·밑단은 없으면 사진 비율로 추정하고 기록에 남긴다.

## 서비스 DB에서 상품 가져오기

손으로 폴더를 만들지 않고, 서비스 DB의 사진과 치수(`garment_measurements`)로 `products_db/`를 채운다. DB는 읽기만 한다.

```
python from_db.py <상품번호> [<상품번호> ...]                      # 고른 상품만
python from_db.py --new                                          # 아직 폴더가 없는 새 옷만
python from_db.py --all                                          # 판매 중인 바지와 상의 전부
python pipeline.py --store store_db sync --products products_db   # 이어서 3D 만들기
```

새 옷을 찾아 만들고, 착용감을 계산하고, S3에 올리는 것까지 한 번에 하려면 `publish.py`를 씁니다. 이미 한 것은 건너뜁니다. 서버에 켜 두려면 `--watch 10`(분)을 붙입니다.

```bash
python publish.py --s3 s3://버킷/original/photos                 # 새 옷만 한 번
python publish.py --s3 s3://버킷/original/photos --ok 상품번호    # "확인 필요"로 멈춘 옷을 눈으로 보고 올리기
python publish.py --s3 ./미리보기 --ok all                        # 목록이 든 폴더에 올려 보기
```

손님 치수로 몸을 만들어 옷을 입히려면 `--person`을 씁니다. 순서는 글자, 성별, 키, 몸무게, 가슴, 허리, 엉덩이(cm, kg)입니다. 글자는 체형의 이름이고, 같은 글자로 다시 올리면 새 몸으로 바뀝니다. 사이트는 손님과 가장 가까운 체형을 고르므로, 그 치수를 넣은 회원에게 이 몸이 나옵니다.

```bash
python publish.py --s3 s3://버킷/original/photos --person z:f:167:57:86:70:94 --only 상품번호,상품번호
```

회원이 사이트에서 체형을 잴 때마다 저절로 만들려면 `--member`와 `--watch`를 함께 씁니다. 6초마다 그 회원의 치수를 보고, 바뀌었을 때만 만듭니다.

```bash
python publish.py --s3 s3://버킷/original/photos --member 이메일 --only 상품번호,상품번호 --no-comfort --watch 0.1
```

폴더에 올려 볼 때는 `3d/products.json`, `3d/fitting.json`, `3d/out/items.json`, `3d/out/comfort.json`을 먼저 넣어 둡니다.

`.env`에 `DATABASE_URL`(읽기 전용 계정이면 좋다)을 적는다. DB의 사진 주소가 `/photos/...`처럼 앞부분 없이 저장되어 있으면 `PHOTO_BASE=https://주소`도 적는다. 사이트가 로그인을 물으면 `PHOTO_BASE=s3://버킷/original/photos`로 적어 AWS 로그인으로 받는다.
필수 치수나 앞면 사진이 없는 옷, 아직 만들 수 없는 옷은 건너뛰고 까닭을 알린다. 추정한 치수는 `product.json`의 `estimated`에 남는다. 색이 여럿이면 색마다 폴더를 만든다.

상의의 가슴이 몸보다 작아 3D를 만들지 못한 사이즈는 그 체형에서만 빼고 나머지를 공개한다. 다른 까닭으로 한 사이즈라도 실패하면 상품 전체를 보류한다.
`--new`는 이미 받은 옷의 치수나 사진이 바뀐 것, 판매가 끝난 것을 모른다. `--all`은 바뀐 내용을 다시 받고, 판매가 끝난 옷의 폴더를 지워 다음 `sync`에서 내려가게 한다. 자주 `--new`, 하루 한 번 `--all`을 권한다.
`store/`를 같이 쓰면 `products/`의 상품이 내려가므로 저장소를 `store_db`로 나눈다.

## 상품이 바뀌면

`sync`를 다시 실행하면 바뀐 부분만 처리한다.

| 바뀐 것 | 처리 |
|---|---|
| 이름, 설명 | 새 버전만 기록. 3D는 재사용 |
| 사이즈 추가, 치수 정정 | 해당 사이즈만 다시 생성 |
| 사진, 소재, 신축성 | 그 상품의 전 사이즈 다시 생성 |
| 이전 내용으로 되돌림 | 저장된 3D 재사용 |
| 새 입력이 잘못됨 | 이전 버전을 계속 공개하고 `failed`로 표시. `get` 결과의 `outdated`가 `true` |
| 자동 처리에 자신이 없음 | `review`로 두고 `approve` 전까지 공개하지 않음 |
| 바지 치수가 의심됨 | 위와 같음. 엉덩이가 허리보다 크지 않음, 밑위가 총장의 25%보다 짧음, 입혀 보니 엉덩이는 맞는데 허리만 모든 사이즈에서 5cm 넘게 부족함 |
| 폴더가 사라짐 | `inactive`로 내리고 3D와 기록은 보관 |

3D 파일 이름은 사진·치수·소재·체형·코드로 만든 지문이다. 지문이 같으면 다시 만들지 않는다.

```
python pipeline.py history <상품>
python pipeline.py approve <상품>
python pipeline.py rollback <상품> <버전>
```

## 꺼내 쓰기

```
python pipeline.py get regular M --body f                               # 저장된 표준 체형
python pipeline.py get regular M --gender f --height 163 --weight 52    # 그 체형으로 생성 후 저장
python pipeline.py demo && python -m http.server 8001                   # http://localhost:8001/webcam_tryon.html
```

같은 옷을 체형이 다른 사람에게 입혀 비교하기:
```
python pipeline.py compare regular f:168:58 f:165:75      # http://localhost:8001/compare.html
```

기획전(빅사이즈, 아동, 맞춤 정장 바지)별로 상품 데이터에서 핏 결과까지 보여주기:
```
python showcase.py scenarios/list.json      # http://localhost:8001/showcase.html
```

켜 두고 요청 받기. Anny를 한 번만 준비하므로 새 체형도 빠르다(개발용, 내 컴퓨터에서만 열림):
```
python pipeline.py serve      # http://127.0.0.1:8002/fit?product=regular&size=M&gender=f&height=163&weight=52
```

표준 체형은 `config.json`에서 바꾼다. 아동은 성별 자리에 `k`를 쓴다(100~165cm).

## 한계

- 바지(반바지 포함), 상의(긴팔, 반팔, 민소매), 치마, 민소매 원피스를 처리한다. 셔츠는 잠근 모양, 재킷은 앞을 연 모양으로만 만든다. 패딩은 지원하지 않는다.
- 셔츠와 재킷의 소매는 끝 14cm만 사진을 쓰고, 그 위는 몸통에서 고른 깨끗한 천으로 채운다. 팔꿈치의 덧댐이나 소매의 그림은 나오지 않는다.
- 상의는 모두 같은 뻣뻣함으로 계산한다. 원단 무게는 바지 흔들림에만 반영한다.
- 앉은 자세에서 조이는 정도(cm)는 계산하지 않는다. 여유 cm는 선 자세 기준이다.
- 여자 162/58 체형의 가슴·허리·엉덩이는 공개 통계를 참고한 어림값이고, 팔 길이는 가정값이다.
- 모델 착용 사진은 거절한다. 피부색으로 판별하므로 놓치는 경우가 있다.
- 무늬 있는 배경은 자동으로 분리하지만 사람이 확인해야 공개된다.
- 상품 페이지를 자동으로 수집하지 않는다. 사진과 치수표는 폴더에 넣어야 한다.
- 몸 둘레는 키·체중으로 추정한 값이라 실제 몸과 다를 수 있다. 허리둘레를 재서 `--waist`로 넣으면 더 가까워진다.
- 아동 체형은 모양을 확인한 정도이며 실제 아동 치수로 검증하지 않았다. 허리 밴딩이 늘어나는 정도도 반영하지 않는다.
- 원단 강성은 상대적인 값이며 실제 원단으로 보정하지 않았다.

## 구성

| 파일 | 역할 |
|---|---|
| `pipeline.py` | 변경 감지, 버전 저장, 명령 |
| `preprocess.py` | 사진·치수·소재 전처리 |
| `from_db.py` | 서비스 DB의 상품을 3D 입력 폴더로 바꾸기 |
| `publish.py` | 새 옷을 만들고 착용감을 계산해 S3에 올리기 |
| `pants_pipeline.py` | 2D 사진 → 3D 바지, 뼈대 연결, 치수 검사 |
| `top_pipeline.py` | 옷본 → 꿰매기 → 중력 계산으로 3D 상의 |
| `skirt_pipeline.py` | 치마의 무늬 그림과 재단 치수. 화면이 치수대로 재단한다 |
| `studio.py`, `studio.html` | 데모 서버, 상품 등록 화면 |
| `shop.html` | 쇼핑몰 화면 |
| `make_body.py` | 키·체중에 맞는 Anny 체형 |
| `webcam_tryon.html` | 웹캠 데모, 지연 측정 |
| `compare.html` | 체형 비교 데모 |
| `showcase.py`, `showcase.html` | 기획전별 과정 데모 |
| `tests/` | 상품 추가·변경·실패·종료 시험 (`python -m pytest -q`) |

사용한 공개 소프트웨어: Anny(Apache-2.0), Three.js(MIT), MediaPipe(Apache-2.0).
