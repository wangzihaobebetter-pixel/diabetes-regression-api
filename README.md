# Diabetes Regression API

EAI6010 Module 5 · Python, Flask and PyTorch

课程练习，展示如何把一个已有的回归模型包装成 HTTP 接口。以下示例使用虚构输入，只验证接口的输入输出格式。该项目没有经过临床验证，不能用于个人健康判断。

## Start locally

Use a Python environment compatible with the packages in [requirements.txt](requirements.txt). Review [app.py](app.py) and use a trusted copy of the included model weights. Run from the repository root.

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m flask --app app run --host 127.0.0.1 --port 10000
```

## Try the two routes

```sh
curl http://127.0.0.1:10000/
curl -X POST http://127.0.0.1:10000/predict -H 'Content-Type: application/json' -d '{"features":[0,0,0,0,0,0,0,0,0,0]}'
```

The first route reports service status. The second expects a list of ten numbers and returns a JSON object with a numeric `prediction` field. The sample does not establish the feature order, preprocessing, accuracy or clinical meaning. The current code assumes a well-formed request and has no authentication. Keep it local for coursework.
