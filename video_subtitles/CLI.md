# 영상 자막 CLI

이 폴더에서 실행합니다. 입력 경로를 생략하면 상위 폴더의 `config.py`에 설정된 입력 폴더를 사용합니다.

```powershell
python main.py --no-turbo --rescue "input/movie.mp4"
python main.py --turbo "input/movie.mp4"
python main.py --turbo --batch-size 1 --recheck "input/movie.mp4"
python main.py --translate-only "output/json/movie_segments.json"
```

| 옵션 | 동작 |
| --- | --- |
| `--turbo` | large-v3-turbo 모델을 선택합니다. 첫 사용 시 모델을 다운로드합니다. |
| `--no-turbo` | large-v3 모델을 선택합니다. |
| `--model` | 직접 모델 이름이나 경로를 지정합니다. Turbo 스위치와 함께 쓸 수 없습니다. |
| `--batch-size N` | 1이면 순차 처리합니다. 음성 감지(VAD)를 사용하는 영화 모드에서 Turbo 기본값은 4이고 나머지는 1입니다. 배치 처리 중 메모리 부족 오류가 나면 순차 처리를 재시도합니다. |
| `--recheck` / `--no-recheck` | 신뢰도가 낮은 구간을 다시 인식합니다. 기본적으로 Turbo 이외의 영화 모드에서 켜집니다. |
| `--rescue` / `--no-rescue` | 영상 시작과 끝을 포함해 6초 넘게 자막이 없는 구간에서 소리가 나는 부분을 다시 인식합니다. 기본값은 설정 파일을 따릅니다. |
| `--skip-translate` | 원문 SRT 및 JSON만 저장합니다. |
| `--translate-only` | 기존 JSON에서 번역을 시작하거나 중단된 번역을 이어갑니다. |

옵션은 실행할 때만 적용됩니다. 모델 옵션을 생략하면 `config.MODEL_NAME`을 사용합니다. 음악 모드 또는 VAD 비활성화 시 순차 처리합니다. 배치 추론은 구간 경계와 인식 결과가 달라질 수 있습니다.

## 저장과 복구

- SRT 출력 단계에서 짧은 자막을 합치고 표시 시간을 조절합니다. JSON에는 이 조정 전의 시간과 인식 신뢰도 지표가 남습니다.
- 기존 오디오 캐시에 검증 정보가 없으면 한 번 다시 추출합니다. 이후 원본 파일의 경로, 크기, 수정 시각과 WAV 상태를 비교합니다.
- 번역 실패 시 실패한 부분을 최대 두 번 재시도합니다. 계속 실패하면 완성본을 유지하고 `*.partial.srt`를 만들며 종료 코드는 0이 아닙니다. 같은 JSON으로 재개하면 완료된 번역을 재사용합니다. 원문 또는 시간이 달라졌거나 이전 버전의 진행 파일만 있으면 처음부터 번역합니다.
- 출력 파일명은 영상 이름을 따릅니다. 같은 이름의 서로 다른 영상은 별도 이름을 사용하세요.

테스트는 `python -B -m unittest discover -s tests`로 실행합니다.
