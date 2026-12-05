function StructOut = vtkread(filename)
    % VTKREAD Reads VTK into a 3D Matlab array.
    % Only implementation performed was for rectilinear grid data types.
    % Output is a struct containing the fields found by reading the file.
    %  Fernando Zigunov, 2023
    
    if ~exist(filename, 'file')
        error('This file does not exist.');
    end

    readCharCount = 5e6;
    
    fid = fopen(filename, 'r','b'); %Reads big-endian files
    readData = 0;
    nextField = '';
    nextFieldType = 'float';
    isNextFieldScalar = 0;
    nextFieldLength = 0;    

    StructOut = struct;

    while (~feof(fid))
        if readData
            %Presizes result
            if isNextFieldScalar
                StructOut.(nextField) = zeros(StructOut.DIMENSIONS);
            else
                StructOut.(nextField) = zeros(nextFieldLength,1);
            end
            %Ready to read the data in the next line
            charsRead = 0;
            while(charsRead < nextFieldLength)
                %Reads next set of characters. Checks if this is the last set
                remChars = nextFieldLength - charsRead;
                readNextChars = min(remChars, readCharCount);
                S = fread(fid, readNextChars, nextFieldType);
                StructOut.(nextField)((charsRead+1):(charsRead+readNextChars)) = S;
                charsRead = charsRead + readNextChars;
                
                disp(['Reading Field ' nextField ':' num2str(charsRead) '/' num2str(nextFieldLength) '(' num2str(100*charsRead/nextFieldLength,3) '%)' '...']);
            end
            readData = 0;
        else
            %Still reading human-readable strings
            S = fgetl(fid);
            try
                S = split(S, ' ');
            catch
                S = {''}; %For some reason the end of file character looks like a number and kills the "split" function
            end
            if contains(upper(S{1}),'X_COORDINATES')
                nextField = 'X_COORDINATES';
                nextFieldType = lower(S{3});
                nextFieldLength = str2double(S{2});
                readData = 1;
                isNextFieldScalar = 0;
            elseif contains(upper(S{1}),'Y_COORDINATES')
                nextField = 'Y_COORDINATES';
                nextFieldType = lower(S{3});
                nextFieldLength = str2double(S{2});
                readData = 1;
                isNextFieldScalar = 0;
            elseif contains(upper(S{1}),'Z_COORDINATES')
                nextField = 'Z_COORDINATES';
                nextFieldType = lower(S{3});
                nextFieldLength = str2double(S{2});
                readData = 1;
                isNextFieldScalar = 0;
            elseif contains(upper(S{1}),'DIMENSIONS')
                StructOut.DIMENSIONS = [str2double(S{2}) str2double(S{3}) str2double(S{4})];
                readData = 0;
            elseif contains(upper(S{1}),'POINT_DATA')
                StructOut.N_POINTS = str2double(S{2});
                nextFieldLength = str2double(S{2});
                readData = 0;
            elseif contains(upper(S{1}),'SCALARS')
                nextField = S{2};
                nextFieldType = lower(S{3});
                readData = 0;
                isNextFieldScalar = 1;
            elseif contains(upper(S{1}),'LOOKUP')
                readData = 1;
            elseif contains(upper(S{1}),'DATASET')
                if ~strcmpi(S{2},'RECTILINEAR_GRID')
                    error('This data set does not contain a rectilinear grid. Other types of grids not yet implemented.');
                end
            end 

        end
    end

    fclose(fid)

end
