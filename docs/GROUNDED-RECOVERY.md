# Source-grounded bounded recovery

`rl_triage.grounded_recovery`는 공개 fact ID를 고르는 모델과 실제 값을 소유한 host를 분리한다.

- 모델은 후보 ID, 여섯 메커니즘 순위, 공개 fact ID만 제안한다.
- host는 선택된 ID를 원본 값과 결합한 뒤 `active_diagnosis.validate_decision`으로 HOLD 결정을 검증한다.
- JSON schema의 후보별 branch는 다른 후보의 mechanics fact를 인용하지 못하게 한다.
- 실행 후보와 시도 횟수, 중복 금지, 채택 판정은 host가 소유한다.
- `no_intervention`은 예산을 소비하지 않는 HOLD 선택이다.
- 도메인 adapter가 만든 receipt는 원본 등록 probe가 아니다. 원본 진단의 실행 권한을 만들지 않는다.
- 공개 개발 receipt는 선택 이후에만 다음 제안의 fact로 추가한다.
- 등록되지 않은 도메인은 `typed_proposal_schema`와 `bind_typed_proposal`을 사용한다. 모델은 후보 ID와 mechanics·observation fact ID를 각각 하나씩 고른다. native 여섯 가설 순위를 만들지 않고 HOLD 경계를 기록한다.

이 모듈은 모델 호출, 파일 쓰기, 시뮬레이션 실행을 수행하지 않는다. provider 원문 보존과 source hash 검증은 host adapter가 담당한다.
