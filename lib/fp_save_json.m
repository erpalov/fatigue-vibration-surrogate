function fp_save_json(path, S)
% FP_SAVE_JSON - save a structure as JSON (PrettyPrint when supported).
    try
        txt = jsonencode(S, 'PrettyPrint', true);
    catch
        txt = jsonencode(S);
    end
    fid = fopen(path, 'w');
    fprintf(fid, '%s', txt);
    fclose(fid);
end
