async function readResponse(response) {
  const type = response.headers.get("content-type") || "";
  const payload = type.includes("application/json")
    ? await response.json()
    : { error: await response.text() };
  if (!response.ok) {
    throw new Error(payload.error || `Request failed with status ${response.status}`);
  }
  return payload;
}

export const api = {
  get(path) {
    return fetch(path, { headers: { Accept: "application/json" } }).then(readResponse);
  },
  postForm(path, formData) {
    return fetch(path, { method: "POST", body: formData, headers: { Accept: "application/json" } }).then(readResponse);
  },
};
