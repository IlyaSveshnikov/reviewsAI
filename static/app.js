const LABEL_ICONS = {
    positive: '😊 Позитивный',
    negative: '😞 Негативный',
    neutral: '😐 Нейтральный',
};

async function analyzeReview() {
    const input = document.getElementById('review-input');
    const btn = document.getElementById('analyze-btn');
    const box = document.getElementById('result-box');
    const labelEl = document.getElementById('result-label');
    const confEl = document.getElementById('result-confidence');

    const text = input.value.trim();
    if (!text) {
        input.focus();
        return;
    }

    btn.disabled = true;
    btn.textContent = 'Анализирую...';
    box.className = 'result-box hidden';

    try {
        const resp = await fetch('/predict', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ text }),
        });

        const data = await resp.json();

        if (!resp.ok) {
            throw new Error(data.error || 'Ошибка сервера');
        }

        const pct = (data.confidence * 100).toFixed(1);
        labelEl.textContent = LABEL_ICONS[data.label] ?? data.label_ru;
        const warning = data.low_confidence ? ' — <span class="low-conf-badge">модель не уверена</span>' : '';
        confEl.innerHTML = `Уверенность: ${pct}%${warning}`;
        box.className = `result-box ${data.label}${data.low_confidence ? ' low-confidence' : ''}`;
    } catch (err) {
        labelEl.textContent = 'Ошибка';
        confEl.textContent = err.message;
        box.className = 'result-box error';
    } finally {
        btn.disabled = false;
        btn.textContent = 'Определить тональность';
    }
}

document.getElementById('review-input').addEventListener('keydown', (e) => {
    if (e.ctrlKey && e.key === 'Enter') {
        analyzeReview();
    }
});
