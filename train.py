
data_collator = DataCollatorForSeq2Seq(
    tokenizer=tokenizer,
    model=model
)

# Calculate 5% warmup steps
total_steps = (
    (len(train_tokenized) // TRAIN_BATCH_SIZE)
    * NUM_EPOCHS
)
warmup_steps = int(total_steps * 0.05)

training_args = Seq2SeqTrainingArguments(
    output_dir="artifacts/nllb_bikol_lora",
    eval_strategy="epoch",
    save_strategy="epoch",
    learning_rate=LEARNING_RATE,
    per_device_train_batch_size=TRAIN_BATCH_SIZE,
    per_device_eval_batch_size=EVAL_BATCH_SIZE,
    weight_decay=0.01,
    num_train_epochs=NUM_EPOCHS,
    predict_with_generate=False,
    logging_steps=50,
    warmup_steps=warmup_steps,
    lr_scheduler_type="linear",
    save_total_limit=2,
    load_best_model_at_end=True,
    metric_for_best_model="eval_loss",
    greater_is_better=False,
    fp16=torch.cuda.is_available(),
    report_to="none",
    seed=SEED
)

trainer = Seq2SeqTrainer(
    model=model,
    args=training_args,
    train_dataset=train_tokenized,
    eval_dataset=val_tokenized,
    data_collator=data_collator,
    processing_class=tokenizer
)

train_result = trainer.train()

trainer.save_model("artifacts/final_lora_adapter")
tokenizer.save_pretrained("artifacts/final_lora_adapter")

print("Training completed. Adapter saved!")
