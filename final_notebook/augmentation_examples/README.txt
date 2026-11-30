Augmentation examples (examples only; the real recordings in dataset/raw are untouched)

Source: session_06, key A, first press, 60 ms clip (10 ms before to 50 ms after the key-down).
1_original.wav          the real click, as recorded
2_shift_earlier_8ms.wav the same click cut 8 ms earlier
3_shift_later_8ms.wav   the same click cut 8 ms later
4_with_noise_25dB.wav   the same click with light noise added (25 dB below the click)
augmentation_examples.png  waveforms and log-mel spectrograms of the four clips

During training these copies are made in memory for every TRAINING click (650 real clicks -> 2,600
training examples). Test clips are never augmented. No outside audio is used.
