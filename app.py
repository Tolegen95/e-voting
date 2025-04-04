import os
import sys
import time
import json
import shutil
import numpy as np
import torch
import dnnlib
import legacy
import requests

from flask import Flask, request, jsonify, render_template, redirect, url_for, session, flash, send_from_directory
from werkzeug.security import generate_password_hash, check_password_hash
from hashlib import sha256
from PIL import Image
from torchvision import transforms
from transformers import AutoImageProcessor, AutoModelForImageClassification, pipeline
from peft import PeftModel

import utils.transport
import utils.session
############################################
#  1. Flask应用初始化 与 全局配置/路径等   #
############################################

app = Flask(__name__)
app.secret_key = '6dbf23122cb5046cc5c0c1b245c75f8e43c59ca8ffeac292715e5078e631d0c9'
app.config['UPLOAD_FOLDER'] = 'uploads'
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# 如果需要区块链端口固定：
# app.run(debug=True, port=5000) 
# （通常写在最下方 __main__ 处）

####################################
#   2. 区块链核心: Block / Blockchain
####################################

class Block:
    def __init__(self, index, transactions, timestamp, previous_hash, nonce=0):
        self.index = index
        self.transactions = transactions
        self.timestamp = timestamp
        self.previous_hash = previous_hash
        self.nonce = nonce

    def compute_hash(self):
        block_string = json.dumps(self.__dict__, sort_keys=True)
        return sha256(block_string.encode()).hexdigest()

class Blockchain:
    difficulty = 2

    def __init__(self):
        self.unconfirmed_transactions = []
        self.chain = []

    def create_genesis_block(self):
        genesis_block = Block(0, [], 0, "0")
        genesis_block.hash = genesis_block.compute_hash()
        self.chain.append(genesis_block)

    @property
    def last_block(self):
        return self.chain[-1]

    def add_block(self, block, proof):
        previous_hash = self.last_block.hash
        if previous_hash != block.previous_hash:
            return False
        if not self.is_valid_proof(block, proof):
            return False
        block.hash = proof
        self.chain.append(block)
        return True

    def proof_of_work(self, block):
        block.nonce = 0
        computed_hash = block.compute_hash()
        while not computed_hash.startswith('0'*Blockchain.difficulty):
            block.nonce += 1
            computed_hash = block.compute_hash()
        return computed_hash

    def add_new_transaction(self, transaction):
        self.unconfirmed_transactions.append(transaction)

    @classmethod
    def is_valid_proof(cls, block, block_hash):
        return (block_hash.startswith('0'*cls.difficulty) and
                block_hash == block.compute_hash())

    @classmethod
    def check_chain_validity(cls, chain):
        previous_hash = "0"
        for block in chain:
            block_hash = block.hash
            delattr(block, "hash")
            if not cls.is_valid_proof(block, block_hash) or previous_hash != block.previous_hash:
                return False
            block.hash, previous_hash = block_hash, block_hash
        return True

    def mine(self):
        if not self.unconfirmed_transactions:
            return False
        last_block = self.last_block
        new_block = Block(index=last_block.index + 1,
                          transactions=self.unconfirmed_transactions,
                          timestamp=time.time(),
                          previous_hash=last_block.hash)
        proof = self.proof_of_work(new_block)
        self.add_block(new_block, proof)
        self.unconfirmed_transactions = []
        return True

# 创建区块链实例并初始化创世区块
blockchain = Blockchain()
blockchain.create_genesis_block()
peers = set()

def readable_time(ts):
    return time.ctime(ts)

##################################
#    3. 模拟用户DB + Deepfake防伪
##################################

users_db = {}  # { voter_id: { "password_hash":..., "embedding":[...] } }

# 用 transformers pipeline for deepfake
deepfake_pipe = pipeline(model="not-lain/deepfake", trust_remote_code=True)

####################################
#   4. 区块链相关API 路由(Flask)   #
####################################

@app.route('/new_transaction', methods=['POST'])
def new_transaction():
    tx_data = request.get_json()
    required_fields = ["voter_id", "party"]
    for field in required_fields:
        if not tx_data.get(field):
            return "Invalid transaction data", 404
    tx_data["timestamp"] = time.time()
    blockchain.add_new_transaction(tx_data)
    return "Success", 201

@app.route('/chain', methods=['GET'])
def get_chain():
    chain_data = []
    for block in blockchain.chain:
        chain_data.append(block.__dict__)
    return json.dumps({
        "length": len(chain_data),
        "chain": chain_data,
        "peers": list(peers)
    })

@app.route('/mine', methods=['GET'])
def mine_unconfirmed_transactions():
    result = blockchain.mine()
    if not result:
        return "No transactions to mine"
    else:
        chain_length = len(blockchain.chain)
        consensus()
        if chain_length == len(blockchain.chain):
            announce_new_block(blockchain.last_block)
        return f"Block #{blockchain.last_block.index} is mined."

@app.route('/pending_tx', methods=['GET'])
def get_pending_tx():
    return json.dumps(blockchain.unconfirmed_transactions)

@app.route('/add_block', methods=['POST'])
def verify_and_add_block():
    block_data = request.get_json()
    block = Block(block_data["index"],
                  block_data["transactions"],
                  block_data["timestamp"],
                  block_data["previous_hash"],
                  block_data["nonce"])
    proof = block_data['hash']
    added = blockchain.add_block(block, proof)
    if not added:
        return "The block was discarded by the node", 400
    return "Block added to the chain", 201

@app.route('/register_node', methods=['POST'])
def register_new_peers():
    node_address = request.get_json().get("node_address")
    if not node_address:
        return "Invalid data", 400
    peers.add(node_address)
    return get_chain()

@app.route('/register_with', methods=['POST'])
def register_with_existing_node():
    node_address = request.get_json().get("node_address")
    if not node_address:
        return "Invalid data", 400
    data = {"node_address": request.host_url}
    headers = {'Content-Type': "application/json"}
    response = requests.post(node_address + "/register_node", data=json.dumps(data), headers=headers)
    if response.status_code == 200:
        chain_dump = response.json()['chain']
        global blockchain, peers
        new_bc = create_chain_from_dump(chain_dump)
        blockchain.chain = new_bc.chain
        peers.update(response.json()['peers'])
        return "Registration successful", 200
    else:
        return response.content, response.status_code

def create_chain_from_dump(chain_dump):
    new_chain = Blockchain()
    new_chain.create_genesis_block()
    for idx, block_data in enumerate(chain_dump):
        if idx == 0:
            continue
        block = Block(block_data["index"],
                      block_data["transactions"],
                      block_data["timestamp"],
                      block_data["previous_hash"],
                      block_data["nonce"])
        proof = block_data['hash']
        added = new_chain.add_block(block, proof)
        if not added:
            raise Exception("The chain dump is tampered!!")
    return new_chain

def consensus():
    global blockchain
    longest_chain = None
    current_len = len(blockchain.chain)
    for node in peers:
        response = requests.get(f"{node}chain")
        length = response.json()['length']
        chain_ = response.json()['chain']
        if length > current_len and Blockchain.check_chain_validity(chain_):
            current_len = length
            longest_chain = chain_
    if longest_chain:
        bc = create_chain_from_dump(longest_chain)
        blockchain.chain = bc.chain
        return True
    return False

def announce_new_block(block):
    for peer in peers:
        url = f"{peer}add_block"
        headers = {'Content-Type': "application/json"}
        requests.post(url, data=json.dumps(block.__dict__, sort_keys=True), headers=headers)


################################
#   5. Web前端路由(投票页面等)  #
################################

@app.route('/')
def index_page():
    """
    原投票的index.html
    - political_parties: 党派列表
    - voter_ids: 样例 voter id
    - posts: 所有记录
    - vote_gain: 统计投票分布
    - readable_time: 辅助函数
    """
    political_parties = ["PartyA", "PartyB", "PartyC"]
    voter_ids = list(users_db.keys())  # 也可用 ["VOID001","VOID002",...]
    posts = []
    for block in blockchain.chain:
        if block.index == 0:
            continue
        for tx in block.transactions:
            posts.append(tx)
    vote_gain = [tx["party"] for tx in posts]

    return render_template("index.html",
                           title="Blockchain E-Voting",
                           node_address=request.host_url,
                           political_parties=political_parties,
                           voter_ids=voter_ids,
                           posts=posts,
                           vote_gain=vote_gain,
                           readable_time=readable_time
                           )

@app.route('/submit', methods=['POST'])
def submit_vote():
    party = request.form.get('party')
    voter_id = request.form.get('voter_id')
    if not party or not voter_id:
        flash("Missing party or voter_id", "error")
        return redirect(url_for('index_page'))

    data = {"voter_id": voter_id, "party": party, "timestamp": time.time()}
    blockchain.add_new_transaction(data)
    flash("Your vote has been submitted! Please click 'Request to mine' to confirm block.", "info")
    return redirect(url_for('index_page'))

########################
# 6. 登录/注册/人脸相关 #
########################

@app.route('/login', methods=['GET'])
def login_page():
    return render_template("login.html")

@app.route('/login_check', methods=['POST'])
def login_check():
    voter_id = request.form.get("voter_id", "")
    pwd = request.form.get("password", "")
    if voter_id not in users_db:
        return "User not found", 401
    user_info = users_db[voter_id]
    if not check_password_hash(user_info["password_hash"], pwd):
        return "Wrong password", 401
    session['logged_in'] = True
    session['voter_id'] = voter_id
    return "Login success", 200

@app.route('/register', methods=['GET','POST'])
def register_page():
    if request.method == 'GET':
        return render_template('register.html')
    else:
        voter_id = request.form.get("voter_id","").strip()
        password = request.form.get("password","").strip()
        if not voter_id or not password:
            return "Missing fields", 400
        if voter_id in users_db:
            return "User already exists!", 400
        users_db[voter_id] = {
            "password_hash": generate_password_hash(password),
            "embedding": None
        }
        return "Register success", 200

@app.route('/enroll_face', methods=['GET','POST'])
def enroll_face():
    if request.method == 'GET':
        return render_template('face_enroll.html')
    else:
        data = request.json
        voter_id = data.get("voter_id","")
        embedding = data.get("embedding",[])
        if voter_id not in users_db:
            return jsonify({"error":"User does not exist"}), 404
        users_db[voter_id]["embedding"] = embedding
        return jsonify({"msg":f"Face embedding enrolled for {voter_id}"}), 200

@app.route('/spoof_check', methods=['POST'])
def spoof_check():
    if 'file' not in request.files:
        return jsonify({"error":"No file field"}),400
    f = request.files['file']
    if f.filename == '':
        return jsonify({"error":"No filename"}),400
    try:
        img = Image.open(f.stream).convert("RGB")
        out = deepfake_pipe.predict(img)
        confs = out["confidences"]
        fake_score = confs.get("Fake",0)
        real_score = confs.get("Real",0)
        is_fake = (fake_score >= real_score)
        return jsonify({
            "is_fake": is_fake,
            "fake_score": float(fake_score),
            "real_score": float(real_score)
        }), 200
    except Exception as e:
        return jsonify({"error":str(e)}),500


##############################################
# 7. StyleGAN3 + ViT/ResNet(LoRA) 图像功能  #
##############################################

# ---- 7.1 加载模型 ----
#  (1) StyleGAN3
sys.path.append(os.path.join(os.path.dirname(__file__), 'stylegan3'))
STYLEGAN3_URL = "https://api.ngc.nvidia.com/v2/models/nvidia/research/stylegan3/versions/1/files/stylegan3-r-ffhqu-256x256.pkl"
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

with dnnlib.util.open_url(STYLEGAN3_URL) as f:
    G = legacy.load_network_pkl(f)['G_ema'].to(device)  # type: ignore

# (2) 分类模型
vit_processor = AutoImageProcessor.from_pretrained("google/vit-base-patch16-224")
rn_processor = AutoImageProcessor.from_pretrained("microsoft/resnet-50")
vit_base = AutoModelForImageClassification.from_pretrained("1ancelot/vit_base")
rn_base  = AutoModelForImageClassification.from_pretrained("1ancelot/rn_base")
vit_model = AutoModelForImageClassification.from_pretrained("google/vit-base-patch16-224", num_labels=2, ignore_mismatched_sizes=True)
rn_model  = AutoModelForImageClassification.from_pretrained("microsoft/resnet-50", num_labels=2, ignore_mismatched_sizes=True)
vit_lora  = PeftModel.from_pretrained(vit_model, "1ancelot/vit_lora")
rn_lora   = PeftModel.from_pretrained(rn_model,  "1ancelot/rn_lora")

# 定义 transforms
vit_transforms = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.Lambda(lambda img: vit_processor(images=img, return_tensors="pt")['pixel_values'].squeeze(0))
])
rn_transforms = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.Lambda(lambda img: rn_processor(images=img, return_tensors="pt")['pixel_values'].squeeze(0))
])

UPLOAD_DIR = "uploads"
MAX_FILE_AGE = 60*60  # 1小时

def cleanup_old_files():
    now = time.time()
    for filename in os.listdir(UPLOAD_DIR):
        file_path = os.path.join(UPLOAD_DIR, filename)
        if os.path.isfile(file_path):
            age = now - os.path.getmtime(file_path)
            if age > MAX_FILE_AGE:
                os.remove(file_path)

@app.before_first_request
def init_cleanup():
    cleanup_old_files()

def seed2vec(G, seed):
    return np.random.RandomState(seed).randn(1, G.z_dim)

def generate_stylegan_image(seed):
    z = seed2vec(G, seed)
    z = torch.from_numpy(z).to(device)
    label = torch.zeros([1, G.c_dim], device=device)  # unconditional
    img = G(z, label, truncation_psi=1.0, noise_mode='const')
    img = (img.permute(0,2,3,1)*127.5 + 128).clamp(0,255).to(torch.uint8)
    pil_img = Image.fromarray(img[0].cpu().numpy(), 'RGB')
    return pil_img

def predict(image_path, classifier_model):
    image = Image.open(image_path).convert("RGB")
    if classifier_model == "vit_base":
        model = vit_base
        processed = vit_transforms(image).unsqueeze(0)
    elif classifier_model == "rn_base":
        model = rn_base
        processed = rn_transforms(image).unsqueeze(0)
    elif classifier_model == "vit_lora":
        model = vit_lora
        processed = vit_transforms(image).unsqueeze(0)
    elif classifier_model == "rn_lora":
        model = rn_lora
        processed = rn_transforms(image).unsqueeze(0)
    else:
        return "Invalid model selected"

    with torch.no_grad():
        outputs = model(processed)
        logits = outputs.logits
        pred_class = logits.argmax(-1).item()

    class_names = {0:"fake", 1:"real"}
    predicted_label = class_names.get(pred_class, "Unknown")
    return f"Predicted Class: {predicted_label}"

# ---- 7.2 Flask路由 ----
# 和原fastapi逻辑对应，只是改为Flask

@app.route('/image', methods=['GET'])
def image_index():
    """
    显示图像处理页面(原 backend.py 的 index.html 改名为 image_index.html)
    """
    return render_template("image_index.html")

@app.route('/upload', methods=['POST'])
def upload_image():
    """
    上传图片 -> 保存 -> 生成ViT/ResNet预处理后的图 -> 将URL返回页面展示
    """
    if 'image' not in request.files:
        flash("No image file provided!", "error")
        return redirect(url_for('image_index'))
    file = request.files['image']
    if file.filename == '':
        flash("No selected file", "error")
        return redirect(url_for('image_index'))

    filename = f"uploaded_{file.filename}"
    image_path = os.path.join(UPLOAD_DIR, filename)
    file.save(image_path)

    # 打开并转RGB
    img = Image.open(image_path).convert("RGB")

    # 分别对ViT/ResNet做预处理，转为tensor再还原为PIL保存
    vit_tensor = vit_transforms(img)
    rn_tensor  = rn_transforms(img)
    vit_processed_img = transforms.ToPILImage()(vit_tensor)
    rn_processed_img  = transforms.ToPILImage()(rn_tensor)

    vit_filename = f"vit_processed_{filename}"
    rn_filename  = f"rn_processed_{filename}"
    vit_path = os.path.join(UPLOAD_DIR, vit_filename)
    rn_path  = os.path.join(UPLOAD_DIR, rn_filename)
    vit_processed_img.save(vit_path)
    rn_processed_img.save(rn_path)

    # 在页面显示
    uploaded_image_url = url_for('serve_uploads', filename=filename)
    vit_processed_url  = url_for('serve_uploads', filename=vit_filename)
    rn_processed_url   = url_for('serve_uploads', filename=rn_filename)

    return render_template("image_index.html",
                           uploaded_image_url = uploaded_image_url,
                           vit_processed_url  = vit_processed_url,
                           rn_processed_url   = rn_processed_url
                           )

@app.route('/generate', methods=['GET'])
def generate_image():
    """
    生成一张随机StyleGAN3人像, 并同样做ViT/ResNet预处理保存后在页面展示
    """
    seed = np.random.randint(0,100000)
    gen_img = generate_stylegan_image(seed)

    gen_filename = f"generated_image_{seed}.png"
    gen_path = os.path.join(UPLOAD_DIR, gen_filename)
    gen_img.save(gen_path)

    # 再做预处理
    vit_tensor = vit_transforms(gen_img)
    rn_tensor  = rn_transforms(gen_img)
    vit_processed = transforms.ToPILImage()(vit_tensor)
    rn_processed  = transforms.ToPILImage()(rn_tensor)

    vit_filename = f"vit_processed_generated_image_{seed}.png"
    rn_filename  = f"rn_processed_generated_image_{seed}.png"
    vit_path = os.path.join(UPLOAD_DIR, vit_filename)
    rn_path  = os.path.join(UPLOAD_DIR, rn_filename)
    vit_processed.save(vit_path)
    rn_processed.save(rn_path)

    generated_image_url = url_for('serve_uploads', filename=gen_filename)
    vit_processed_url   = url_for('serve_uploads', filename=vit_filename)
    rn_processed_url    = url_for('serve_uploads', filename=rn_filename)

    return render_template("image_index.html",
                           generated_image_url=generated_image_url,
                           vit_processed_url =vit_processed_url,
                           rn_processed_url =rn_processed_url
                           )

@app.route('/classify', methods=['POST'])
def classify_image():
    """
    前端JS提交processed_image_url + classifier_model, 后端进行预测
    """
    processed_image_url = request.form.get("processed_image_url", "")
    classifier_model = request.form.get("classifier_model", "")
    if not processed_image_url:
        return jsonify({"error":"No processed_image_url"}), 400
    
    # 把URL转成文件路径
    # processed_image_url 类似 "/uploads/xxx.png"
    filename = os.path.basename(processed_image_url)
    local_path = os.path.join(UPLOAD_DIR, filename)
    if not os.path.exists(local_path):
        return jsonify({"error":"File not found"}), 404

    prediction = predict(local_path, classifier_model)
    return jsonify({"prediction":prediction})

@app.route('/uploads/<path:filename>')
def serve_uploads(filename):
    """
    访问 http://.../uploads/xxx.png 以查看上传/生成的图像
    """
    return send_from_directory(UPLOAD_DIR, filename)

################################
#   启动入口
################################
if __name__ == '__main__':
    # 启动Flask
    app.run(debug=True, port=5000)
