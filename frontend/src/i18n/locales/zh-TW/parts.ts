const parts = {
  "adminKey.title": "需要管理員金鑰",
  "adminKey.field": "管理員金鑰",
  "adminKey.submit": "送出",
  "adminKey.cancel": "取消",
  "adminKey.body":
    "伺服器不允許目前連線的權限做這件事。請貼上管理員金鑰，或伺服器的存取權杖。這個瀏覽器分頁會保留它，直到被拒絕或連線變更為止。",
  "adminKey.runHere":
    "要建立金鑰，請在這台 Mac（執行伺服器的這台）的終端機執行：",
  "adminKey.runThere":
    "伺服器在另一台 Mac 上。請在執行伺服器的那台 Mac 的終端機執行，不是在這台電腦上：",
  "adminKey.engine": "引擎：{url}",
  "adminKey.why.unknown":
    "伺服器不認得這把金鑰：可能貼錯、已刪除，或是另一台伺服器的金鑰。",
  "adminKey.why.scope":
    "這把金鑰有效，但沒有 admin 權限。請用上面的指令建立一把。",
  "adminKey.why.disabled": "這把金鑰已停用。",
  "adminKey.why.expired": "這把金鑰已過期。",
  "adminKey.why.locked":
    "伺服器讀不到金鑰檔，因此不接受任何金鑰。請在執行伺服器的 Mac 上修復。",
  "adminKey.why.throttled":
    "這台電腦失敗次數過多，而且這次的金鑰也沒有通過。請等一分鐘，再用正確的金鑰。",
  "adminKey.why.origin":
    "這個頁面的位址與它寫入的位址不同，因此伺服器拒絕。請從主控台本身的位址開啟。",
  "adminKey.why.noauth":
    "這台伺服器沒有設定任何金鑰或權杖，因此不論送什麼金鑰，都只接受它本機的這類請求。請先在那台 Mac 上建立金鑰；有了金鑰之後，這裡就會被接受。",
  "adminKey.why.other": "伺服器拒絕了這個請求。",
  "leftOut.title": "沒有列出的項目（{n}）",
  "leftOut.reason.missing": "資料夾不在了",
  "leftOut.reason.incomplete": "下載沒有完成",
  "leftOut.reason.weights_only":
    "只有權重、沒有 config（LoRA、ControlNet 或其他零件）",
  "leftOut.reason.part": "影像管線的零件",
  "leftOut.reason.drafter": "drafter：只隨目標模型執行",
  "leftOut.reason.encoder": "encoder：不產生文字",
  "leftOut.reason.alias": "與清單中另一個模型權重相同",
};
export default parts;
