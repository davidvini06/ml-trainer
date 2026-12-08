import { useState } from 'react';
import { CLIENT_SCHEMA, validateClient } from '../ml/serving';
import { SimFigure } from './common2d';

const GOOD = '{\n  "tenure_months": 5,\n  "monthly_fee": 42.5,\n  "support_calls": 4,\n  "tariff": "basic",\n  "region": "north"\n}';
const PRESETS: { label: string; body: string }[] = [
  { label: 'корректный', body: GOOD },
  { label: 'опечатка в поле', body: GOOD.replace('"tenure_months"', '"tenure_month"') },
  { label: 'числа строками', body: GOOD.replace('5,', '"5",').replace('4,', '"4",') },
  { label: 'новый тариф', body: GOOD.replace('"basic"', '"gold"') },
  { label: 'без платежа', body: GOOD.replace('  "monthly_fee": 42.5,\n', '') },
  { label: 'всё плохо', body: '{\n  "tenure_months": -3,\n  "support_calls": 2.5,\n  "tariff": "gold",\n  "region": "",\n  "vip": true\n}' },
];

/** Тело POST /predict → тот же ответ, что дал бы FastAPI со схемой Client из examples/fastapi_service/app.py. */
export default function ApiRequestSim() {
  const [body, setBody] = useState(GOOD);
  let parsed: unknown;
  let jsonErr = '';
  try { parsed = JSON.parse(body); } catch (e) { jsonErr = (e as Error).message; }
  const isObj = !jsonErr && typeof parsed === 'object' && parsed !== null && !Array.isArray(parsed);
  const res = isObj ? validateClient(parsed) : null;
  const status = res?.ok ? 200 : 422;
  const response = jsonErr ? '— тело не разобралось как JSON (type: json_invalid) —'
    : !isObj ? '— тело должно быть JSON-объектом —'
      : res!.ok ? JSON.stringify(res!.value, null, 2)
        : JSON.stringify({ detail: res!.errors.map((e) => ({ type: e.type, loc: ['body', ...e.loc], msg: e.msg })) }, null, 2).replace(/\[\s+"body",\s+"([^"]*)"\s+\]/g, '["body", "$1"]');
  return (
    <SimFigure title="POST /predict: что пропустит pydantic" badge="API" controls={
      <div className="sim-controls-col">
        <div className="row" style={{ flexWrap: 'wrap', gap: 6 }}>
          {PRESETS.map((p) => <button key={p.label} type="button" className={body === p.body ? 'chip active' : 'chip'} onClick={() => setBody(p.body)}>{p.label}</button>)}
        </div>
        <table className="mini-table">
          <thead><tr><th>поле</th><th>тип и ограничения</th></tr></thead>
          <tbody>{CLIENT_SCHEMA.map((f) => <tr key={f.name}><td><code>{f.name}</code></td><td>{f.doc}</td></tr>)}<tr><td colSpan={2}>лишние поля запрещены (extra=&quot;forbid&quot;)</td></tr></tbody>
        </table>
        <div className="muted small">
          Правила и тексты ошибок совпадают с pydantic v2 (проверено тестами на тех же запросах). pydantic в обычном режиме приводит типы: строка «5» станет 5.0, а 4.0 — целым 4.
          В ответ 422 FastAPI кладёт ещё поле input; здесь оно опущено.
          Если всё валидно, сервис соберёт из тела строку DataFrame и вызовет pipeline.predict_proba.
        </div>
      </div>
    }>
      <div className="api-sim">
        <div>
          <div className="plot-caption">тело запроса (редактируй)</div>
          <textarea className="api-body" spellCheck={false} value={body} onChange={(e) => setBody(e.target.value)} aria-label="Тело запроса JSON" />
        </div>
        <div>
          <div className="plot-caption">ответ: <span className={status === 200 ? 'text-green' : 'text-red'}>{status === 200 ? '200 OK — валидированные данные' : '422 Unprocessable Entity'}</span></div>
          <pre className="api-response">{response}</pre>
        </div>
      </div>
    </SimFigure>
  );
}
