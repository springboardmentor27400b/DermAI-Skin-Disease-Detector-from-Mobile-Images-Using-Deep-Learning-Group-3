export function localDateInputValue(value) {
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return "";
  return `${date.getFullYear()}-${String(date.getMonth() + 1).padStart(2, "0")}-${String(date.getDate()).padStart(2, "0")}`;
}

export function filterAnalysisRecordsByDate(records, filters = {}) {
  const from = filters.from || "";
  const to = filters.to || "";
  return (Array.isArray(records) ? records : []).filter((record) => {
    const date = localDateInputValue(record?.created_at);
    if (!date) return !from && !to;
    return (!from || date >= from) && (!to || date <= to);
  });
}
