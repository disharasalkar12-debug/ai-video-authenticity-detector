from detector.ml_model.predictor import predict_face

result = predict_face(
    "processed_dataset/test/face_deepfake/26_13__secret_conversation__XRS5W2NC_0019.jpg"
)

print(result)