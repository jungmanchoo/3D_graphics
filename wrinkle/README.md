# wrinkle: 옷을 저장할 때 NeDO로 주름 더하기

3d-pipeline이 만든 옷에 NeDO로 섬세한 주름을 더한다. 원래 옷은 그대로 두고 `_fine.glb`를 따로 만든다.

| 순서 | 명령 | 어디서 |
|---|---|---|
| 1 | `python wrinkle/wrinkle.py prepare out/f/slacks_066.glb work/slacks_066 --fabric poly` | 아무 컴퓨터 |
| 2 | `python wrinkle/wrinkle.py run work/slacks_066 --nedo ~/nedo` | **NVIDIA GPU 서버** |
| 3 | `python wrinkle/wrinkle.py finish out/f/slacks_066.glb work/slacks_066 out/f/slacks_066_fine.glb` | 아무 컴퓨터 |

1번과 3번에는 `pip install numpy scipy pillow warp-lang`이 필요하다. 2번은 NeDO의 설치 방법을 따른다. 이전 팀원이 쓴 버전은 `env.lock.txt`에 있다.

3번은 천이 늘어났거나 몸을 뚫었으면 저장하지 않는다. 그때는 원래 옷을 쓴다.

## 확인한 것 (12월 24일)

- 바지 6종은 1번을 통과했다. 천끼리 겹친 곳이 0~20곳이다.
- 니트와 맨투맨은 500곳 넘게 겹쳐 아직 NeDO에 넣을 수 없다. 원피스는 이 코드가 아직 읽지 못한다.
- 2번은 캐글 T4에서 바지 6종이 끝까지 돌았다(사이즈 하나에 약 7분). 캐글에서는 `kaggle_nedo.ipynb`를 쓴다.
- 3번은 6종 모두 통과했다. 천이 늘어난 정도는 중앙값 0.4% 이하, 몸을 2mm 넘게 뚫은 점은 0%다.

| 바지 | 엉덩이 천 둘레 변화 | 잔주름 깊이(전 → 후) | 바닥에 눕힌 점 |
|---|---|---|---|
| slacks_066 | -1.8cm | 1.79 → 1.59mm | 1.0% |
| bluedenim_L | -3.3cm | 1.92 → 2.19mm | 2.8% |
| covernat_M | -3.1cm | 1.61 → 1.93mm | 3.2% |
| regular_M | -3.3cm | 1.48 → 2.33mm | 4.7% |
| magoren_M | -0.7cm | 1.56 → 1.53mm | 1.8% |
| znuz_M | -1.9cm | 1.66 → 1.99mm | 2.9% |

잔주름 깊이는 반지름 3cm 안의 천이 평평한 면에서 벗어난 정도다.

## 남은 문제

- 엉덩이 천이 최대 3.3cm 줄어든다. 둘레 변화는 출력만 하고 막지 않는다. **압력과 사이즈 추천은 원래 옷으로 계산하므로 영향이 없다.**
- NeDO에 바닥이 없어 긴 바지의 밑단이 바닥 아래로 내려간다. 지금은 바닥에 눕힌다.
- regular_M과 znuz_M은 천끼리 겹친 곳이 늘었다(20 → 96곳, 15 → 57곳).
- `_fine.glb`를 움직이는 화면에 넣으면 모양이 망가진다. 멈춘 화면에만 쓴다. 멈춘 화면은 아직 없다.

## 가져온 것

`tools.py`와 NeDO 설정값은 이전 팀원의 t-man-fit(a2e3532)에서 가져왔다.
