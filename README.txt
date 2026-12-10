Scent.ai — 폴더 구조

index.html        페이지 뼈대 (지도, 제목, 아이콘, 입력창, 패널)
css/style.css     디자인 (맨 위 :root 의 --bg 아이보리, --ink 초록 등을 바꾸면 전체 색이 바뀜)
js/app.js         동작 (지도, 모델 ①②③ 계산, 번역기, 저장)
icons/            웹 아이콘 (favicon.svg 를 바꾸면 브라우저 탭 아이콘이 바뀜)
data/             학습 결과 (VAE 좌표·디코더, 향수 목록)

GitHub Pages: 저장소에 이 폴더의 "내용물"을 올리고 Settings → Pages → Deploy from a branch → main, /(root)
Netlify: 이 폴더를 https://app.netlify.com/drop 에 끌어다 놓기

번역기 기본값은 브라우저 안의 무료 CLIP (첫 입력 때 약 150MB 다운로드, 이후 캐시). 발표 전에 미리 한 번 열어 둘 것.
AI 아이콘 → Translator settings 에서 Claude API 키, Unsplash 키를 넣을 수 있음 (그 브라우저에만 저장).
