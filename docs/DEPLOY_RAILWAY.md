# Развёртывание OMNIA AI 3.0 на Railway

## Текущее развёртывание

Проект уже развёрнут и подключён к GitHub:

- Приложение: https://omnia-ai-mobile-production.up.railway.app
- Railway project: `48b9d2b6-d69d-423d-8a1e-46c18201ebf0`
- Environment: `production`
- App service: `omnia-ai-mobile`
- PostgreSQL service: `Postgres`
- GitHub repository: `balakvladimir1979-lgtm/Omniy-ai`, branch `main`

Не создавайте второй проект или вторую базу без отдельной необходимости. GitHub push в `main` разворачивается Railway. После изменений проверяйте, что deployment перешёл в `SUCCESS`.

## Что уже подключено

- Docker-сервис собирает backend и мобильную PWA из корня репозитория.
- Публичный HTTPS-домен Railway.
- PostgreSQL service с томом; приложение получает `DATABASE_URL` через Railway reference.
- `OPENAI_API_KEY`, `OMNIA_LOGIN_PASSWORD`, `OMNIA_SESSION_SECRET`.
- VAPID-пара для Web Push.
- `TELEGRAM_WEBHOOK_SECRET`.

Секретные значения не копируйте в GitHub, не отправляйте в чат и не вставляйте в JavaScript.

## Что требуется для Telegram

В Railway → app service → Variables добавьте:

1. `TELEGRAM_BOT_TOKEN` — токен, который выдаёт BotFather.
2. `TELEGRAM_ALLOWED_USER_IDS` — числовой Telegram user ID, которому разрешено пользоваться ботом. Несколько ID разделяются запятыми.

`TELEGRAM_WEBHOOK_SECRET` уже настроен в защищённых переменных. После добавления токена и ID:
1. Откройте приложение и войдите.
2. Перейдите в «Настройки».
3. Нажмите «Настроить Telegram webhook».

Не передавайте BotFather token в чат.

## Установка на Android

1. Откройте https://omnia-ai-mobile-production.up.railway.app в Chrome.
2. Введите пароль OMNIA, заданный в Railway.
3. Откройте меню Chrome (три точки).
4. Нажмите «Установить приложение» или «Добавить на главный экран».
5. Запустите OMNIA с нового значка.

Это устанавливаемая PWA, не подписанный APK. Для фоновых уведомлений откройте раздел «Задачи», нажмите «Разрешить уведомления» и разрешите их в Chrome/Android. Кнопка создаёт push-подписку и отправляет тестовое уведомление.

## Диагностика после изменений

- `GET /health` должен вернуть `status: ok`, `persistent_memory_ready: true`, `push_configured: true` и `scheduled_automation_running: true`.
- После входа откройте «Настройки» → «Проверить все модули».
- «Проверить подключение ИИ» делает небольшой запрос к OpenAI API; API usage может тарифицироваться отдельно от ChatGPT.
- Для Telegram статус должен стать «настроен» после добавления двух обязательных переменных и настройки webhook.

## Важно

- Платёж за ChatGPT и использование OpenAI API — разные вещи. Запросы API тарифицируются отдельно.
- Railway PostgreSQL и приложение могут расходовать платные ресурсы согласно тарифу workspace.
- Локальная языковая модель на телефоне пока не реализована.
- Команда агентов выполняет три последовательных облачных запроса; это не автономный исполнитель внешних действий.
