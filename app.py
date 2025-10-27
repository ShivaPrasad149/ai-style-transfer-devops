from flask import Flask, request, send_file, render_template, jsonify
from style_transfer import style_model
from PIL import Image
import io
import os

app = Flask(__name__)

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/stylize', methods=['POST'])
def stylize():
    try:
        if 'image' not in request.files:
            return jsonify({'error': 'No image file provided'}), 400
        
        image_file = request.files['image']
        style_name = request.form.get('style', 'van_gogh')
        
        if image_file.filename == '':
            return jsonify({'error': 'No image selected'}), 400
        
        # Apply style transfer
        result_image = style_model.apply_style(image_file, style_name)
        
        # Convert to bytes
        img_io = io.BytesIO()
        result_image.save(img_io, 'JPEG', quality=95)
        img_io.seek(0)
        
        return send_file(img_io, mimetype='image/jpeg')
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/styles')
def get_styles():
    """Return available styles"""
    styles = [{'id': k, 'name': k.replace('_', ' ').title()} 
              for k in style_model.available_styles.keys()]
    return jsonify(styles)

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=8000, debug=True)