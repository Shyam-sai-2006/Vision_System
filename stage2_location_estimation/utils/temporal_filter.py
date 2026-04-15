from collections import deque, Counter

class TemporalFilter:
    def __init__(self, window_size=15):
        """
        window_size: Number of frames to look back for voting. 
        15 frames at 30fps = 0.5 seconds of history.
        """
        self.window_size = window_size
        self.history = {} # person_id -> deque of row/col tuples

    def smooth_assignments(self, resolved_entities):
        """
        Updates the history for each person and returns the majority-voted seat.
        """
        smoothed_output = []

        for entity in resolved_entities:
            pid = entity['person_id']
            current_seat = (entity['assigned_row'], entity['assigned_col'])

            if pid not in self.history:
                self.history[pid] = deque(maxlen=self.window_size)
            
            self.history[pid].append(current_seat)

            # Perform Voting
            votes = Counter(self.history[pid])
            most_common_seat, count = votes.most_common(1)[0]

            # Update entity with the "Voted" seat
            entity['assigned_row'] = most_common_seat[0]
            entity['assigned_col'] = most_common_seat[1]
            entity['confidence_score'] = count / len(self.history[pid])
            
            smoothed_output.append(entity)

        return smoothed_output