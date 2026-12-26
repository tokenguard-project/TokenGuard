const fs = require("fs");
const path = require("path");
const JavaScriptObfuscator = require("javascript-obfuscator");

// 路径常量（全部基于脚本位置推导）
const DESKTOP_DIR = path.resolve(__dirname, "..");   // scripts/ 的上一级 = desktop/
const DIST_SRC    = path.join(DESKTOP_DIR, "dist");
const FLOAT_SRC   = path.join(DESKTOP_DIR, "src", "float");
const PKG_SRC     = path.join(DESKTOP_DIR, "package.json");
const STAGING     = path.join(DESKTOP_DIR, "build-staging");
const DIST_DST    = path.join(STAGING, "dist");
const FLOAT_DST   = path.join(STAGING, "src", "float");
const PKG_DST     = path.join(STAGING, "package.json");

// 混淆选项（写死，两套只差一个 target 字段）
const baseOptions = {
  compact: true,
  identifierNamesGenerator: "hexadecimal",
  renameGlobals: false,
  renameProperties: false,          // 关键：绝不改属性名。window.X 模块边界、contextBridge 暴露的
                                    // tokenToolFloating、module.exports 导出名、DOM 的 obj.dataset/属性
                                    // 访问全靠属性名，改了运行时和测试都会断。
  stringArray: true,
  stringArrayEncoding: ["base64"],
  stringArrayThreshold: 0.75,
  controlFlowFlattening: true,
  controlFlowFlatteningThreshold: 0.75,
  deadCodeInjection: false,
  numbersToExpressions: true,
  simplify: true,
  splitStrings: false,
  selfDefending: false,             // 关键：契约测试会把 dist/main.js 丢进 vm 执行，
                                    // selfDefending 会检测并破坏这种执行环境。
  debugProtection: false,           // 关键：同上。
  disableConsoleOutput: false,
  sourceMap: false,
};
const distOptions  = Object.assign({}, baseOptions, { target: "node" });    // dist 跑在 Electron 主进程/Node
const floatOptions = Object.assign({}, baseOptions, { target: "browser" }); // src/float 跑在渲染进程/浏览器

let obfuscatedCount = 0;

// 混淆单个文件：读文本 → 混淆 → 写目标，打印相对名
function obfuscateFile(srcFile, dstFile, options) {
  const code = fs.readFileSync(srcFile, "utf8");
  const obfuscated = JavaScriptObfuscator.obfuscate(code, options).getObfuscatedCode();
  fs.writeFileSync(dstFile, obfuscated, "utf8");
  console.log(path.relative(DESKTOP_DIR, srcFile));
  obfuscatedCount++;
}

// 递归复制 src/float → build-staging，保留子目录结构；.js 混淆，其余原样
function copyTree(srcDir, dstDir) {
  fs.mkdirSync(dstDir, { recursive: true });
  for (const entry of fs.readdirSync(srcDir)) {
    if (entry === "demo-data") continue; // 打包规则排除整个 demo-data/ 子目录
    const srcPath = path.join(srcDir, entry);
    const dstPath = path.join(dstDir, entry);
    const stat = fs.statSync(srcPath);
    if (stat.isDirectory()) {
      copyTree(srcPath, dstPath);
    } else if (entry.endsWith(".map")) {
      continue;
    } else if (entry.endsWith(".js")) {
      obfuscateFile(srcPath, dstPath, floatOptions);
    } else {
      fs.copyFileSync(srcPath, dstPath);
    }
  }
}

// 边界：dist/ 或 src/float/ 不存在时报错退出（说明要先 tsc）
if (!fs.existsSync(DIST_SRC)) {
  throw new Error(`dist/ 不存在（${DIST_SRC}），请先运行 tsc`);
}
if (!fs.existsSync(FLOAT_SRC)) {
  throw new Error(`src/float/ 不存在（${FLOAT_SRC}）`);
}

// 1. 幂等：清空并重建暂存目录
fs.rmSync(STAGING, { recursive: true, force: true });
fs.mkdirSync(STAGING, { recursive: true });

// 2. 复制并混淆 dist（平铺目录，只有文件、无子目录）
fs.mkdirSync(DIST_DST, { recursive: true });
for (const entry of fs.readdirSync(DIST_SRC)) {
  if (entry === "preload.js") continue;      // 打包规则本就排除它
  if (entry.endsWith(".map")) continue;      // 跳过 sourcemap
  const srcPath = path.join(DIST_SRC, entry);
  const dstPath = path.join(DIST_DST, entry);
  if (entry.endsWith(".js")) {
    obfuscateFile(srcPath, dstPath, distOptions);
  } else {
    fs.copyFileSync(srcPath, dstPath);       // 防御性，正常不会有
  }
}

// 3. 复制并混淆 src/float
copyTree(FLOAT_SRC, FLOAT_DST);

// 4. 复制 package.json
fs.copyFileSync(PKG_SRC, PKG_DST);

// 5. 结尾统计
console.log(`obfuscated ${obfuscatedCount} files -> build-staging`);
